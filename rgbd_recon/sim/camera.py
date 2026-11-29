"""RGB-D camera built on Isaac Sim 6.2's ``RtxCamera`` + ``CameraSensor``.

The camera pose exposed by this module is always the optical-frame transform
``T_world_from_camera_optical`` (X right, Y down, Z forward).  Isaac/USD camera
prims look down their local -Z with +Y up, so the conversion is explicit and
lives in :mod:`rgbd_recon.transforms` rather than in ad-hoc sign flips here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..transforms import (
    CAMERA_USD_FRAME,
    WORLD_FRAME,
    Transform,
    look_at_rotation,
    matrix_from_quaternion_wxyz,
    quaternion_wxyz_from_matrix,
    usd_from_optical,
)
from ..types import CameraIntrinsics


@dataclass(frozen=True)
class CameraConfig:
    """Camera and lens parameters, all lengths in metres."""

    resolution_hw: tuple[int, int] = (240, 320)
    eye_world_m: tuple[float, float, float] = (1.4, -1.4, 1.2)
    target_world_m: tuple[float, float, float] = (0.0, 0.0, 0.3)
    up_world: tuple[float, float, float] = (0.0, 0.0, 1.0)
    focal_length_m: float = 0.024
    horizontal_aperture_m: float = 0.036
    vertical_aperture_m: float = 0.027
    near_clip_m: float = 0.01
    far_clip_m: float = 100.0
    tick_rate_hz: float = 30.0


class RGBDCamera:
    """Owns one ``RtxCamera`` prim and its ``CameraSensor`` runtime."""

    def __init__(self, config: CameraConfig | None = None, path: str = "/World/RGBD_Camera") -> None:
        from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera

        self.config = config or CameraConfig()
        height, width = self.config.resolution_hw
        if height <= 0 or width <= 0:
            raise ValueError(f"invalid resolution {self.config.resolution_hw}")
        if self.config.focal_length_m <= 0.0:
            raise ValueError("focal_length_m must be positive")

        self._rtx_camera = RtxCamera(path, tick_rate=self.config.tick_rate_hz)
        camera = self._rtx_camera.camera
        camera.set_focal_lengths(self.config.focal_length_m)
        camera.set_apertures(
            horizontal_apertures=self.config.horizontal_aperture_m,
            vertical_apertures=self.config.vertical_aperture_m,
        )
        camera.set_clipping_ranges(self.config.near_clip_m, self.config.far_clip_m)

        rotation_world_from_usd = look_at_rotation(
            self.config.eye_world_m, self.config.target_world_m, up=self.config.up_world
        )
        quaternion = quaternion_wxyz_from_matrix(rotation_world_from_usd)
        self._rtx_camera.set_world_poses(
            positions=np.asarray([self.config.eye_world_m], dtype=np.float64),
            orientations=np.asarray([quaternion], dtype=np.float64),
        )

        self._sensor = CameraSensor(
            self._rtx_camera,
            resolution=self.config.resolution_hw,
            annotators=["rgb", "distance_to_image_plane", "pointcloud"],
            annotator_init_params={"pointcloud": {"includeUnlabelled": True}},
        )
        self._intrinsics = self._read_intrinsics()
        self._camera_pose = self._read_camera_pose()

    @property
    def sensor(self):
        return self._sensor

    @property
    def rtx_camera(self):
        return self._rtx_camera

    @property
    def intrinsics(self) -> CameraIntrinsics:
        return self._intrinsics

    @property
    def camera_pose(self) -> Transform:
        """``T_world_from_camera_optical`` read back from the USD prim."""
        return self._camera_pose

    def refresh(self) -> Transform:
        """Re-read intrinsics and the actual world pose from the live prim.

        The sensor and the USD camera are separate handles; call this after
        moving the camera and after the render updates have settled so the
        frame metadata uses the *actual* pose rather than a stale command.
        """
        self._intrinsics = self._read_intrinsics()
        self._camera_pose = self._read_camera_pose()
        return self._camera_pose

    def set_world_pose(
        self,
        eye_world_m,
        target_world_m,
        up_world=(0.0, 0.0, 1.0),
    ) -> Transform:
        """Teleport the camera to ``eye -> target`` and re-read its pose.

        The caller is responsible for stepping the app until the renderer has
        consumed the new pose; this method only sets the USD transform.
        """
        eye = np.asarray(eye_world_m, dtype=np.float64).reshape(3)
        target = np.asarray(target_world_m, dtype=np.float64).reshape(3)
        up = np.asarray(up_world, dtype=np.float64).reshape(3)
        rotation_world_from_usd = look_at_rotation(eye, target, up=up)
        quaternion = quaternion_wxyz_from_matrix(rotation_world_from_usd)
        self._rtx_camera.set_world_poses(
            positions=np.asarray([eye], dtype=np.float64),
            orientations=np.asarray([quaternion], dtype=np.float64),
        )
        return self.refresh()

    def _read_intrinsics(self) -> CameraIntrinsics:
        camera = self._rtx_camera.camera
        focal = np.asarray(camera.get_focal_lengths().numpy(), dtype=np.float64).reshape(-1)[0]
        horizontal, vertical = camera.get_apertures()
        aperture_h = float(np.asarray(horizontal.numpy(), dtype=np.float64).reshape(-1)[0])
        aperture_v = float(np.asarray(vertical.numpy(), dtype=np.float64).reshape(-1)[0])
        if aperture_h <= 0.0 or aperture_v <= 0.0:
            raise RuntimeError(f"non-positive camera apertures: {aperture_h}, {aperture_v}")

        height, width = self.config.resolution_hw
        return CameraIntrinsics(
            width=width,
            height=height,
            fx=float(focal / aperture_h * width),
            fy=float(focal / aperture_v * height),
            # USD/Replicator principal point is the image centre for this
            # camera; there are no authored lens offsets in M1-A.
            cx=(width - 1) / 2.0,
            cy=(height - 1) / 2.0,
        )

    def _read_camera_pose(self) -> Transform:
        positions, orientations = self._rtx_camera.get_world_poses()
        position = np.asarray(positions.numpy(), dtype=np.float64).reshape(-1, 3)[0]
        quaternion = np.asarray(orientations.numpy(), dtype=np.float64).reshape(-1, 4)[0]
        rotation_world_from_usd = matrix_from_quaternion_wxyz(quaternion)
        transform_world_from_usd = Transform(
            rotation_world_from_usd,
            position,
            CAMERA_USD_FRAME,
            WORLD_FRAME,
        )
        return transform_world_from_usd.compose(usd_from_optical())
