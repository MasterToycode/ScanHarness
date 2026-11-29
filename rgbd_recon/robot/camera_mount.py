"""Fixed camera mount on the UR10e wrist and pose conversions."""

from __future__ import annotations

import numpy as np

from ..transforms import (
    CAMERA_OPTICAL_FRAME,
    WORLD_FRAME,
    Transform,
    look_at_rotation,
    usd_from_optical,
)

TOOL_FRAME = "wrist_3_link"
MOUNT_TRANSLATION_M = (0.0, 0.0, 0.08)


def tool_from_camera_optical(
    translation_m: tuple[float, float, float] = MOUNT_TRANSLATION_M,
) -> Transform:
    """Camera optical frame -> wrist/tool frame.

    The optical +Z (viewing direction) is aligned with the tool +Z.  The
    translation is expressed in the tool frame.
    """
    t = np.asarray(translation_m, dtype=np.float64)
    return Transform(np.eye(3, dtype=np.float64), t, CAMERA_OPTICAL_FRAME, TOOL_FRAME)


def tool_from_camera_usd(
    translation_m: tuple[float, float, float] = MOUNT_TRANSLATION_M,
) -> Transform:
    """USD camera frame -> wrist/tool frame, for authoring the camera prim."""
    optical_from_usd = usd_from_optical().inverse()
    return tool_from_camera_optical(translation_m).compose(optical_from_usd)


def camera_optical_from_look_at(
    eye_world_m,
    target_world_m,
    *,
    up_world=(0.0, 0.0, 1.0),
) -> Transform:
    """Build ``camera_optical -> world`` from a look-at pair."""
    eye = np.asarray(eye_world_m, dtype=np.float64)
    target = np.asarray(target_world_m, dtype=np.float64)
    R_world_from_usd = look_at_rotation(eye, target, up=up_world)
    R_world_from_optical = R_world_from_usd @ usd_from_optical().rotation
    return Transform(R_world_from_optical, eye, CAMERA_OPTICAL_FRAME, WORLD_FRAME)


def tool_target_from_camera_target(
    camera_target_world: Transform,
    *,
    world_from_base: Transform,
    translation_m: tuple[float, float, float] = MOUNT_TRANSLATION_M,
) -> Transform:
    """Convert a desired camera pose into the wrist target in the base frame."""
    mount = tool_from_camera_optical(translation_m)
    world_from_tool = camera_target_world.compose(mount.inverse())
    return world_from_base.inverse().compose(world_from_tool)
