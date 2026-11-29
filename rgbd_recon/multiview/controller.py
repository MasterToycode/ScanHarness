"""Move one Isaac Sim RGB-D camera between configured viewpoints."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..transforms import (
    CAMERA_OPTICAL_FRAME,
    WORLD_FRAME,
    Transform,
    look_at_rotation,
    usd_from_optical,
)
from ..types import RGBDFrame
from ..sim.camera import RGBDCamera
from ..sim.capture import capture_frame
from .viewpoints import ViewSpec


def _rotation_delta_deg(a: np.ndarray, b: np.ndarray) -> float:
    cosine = (float(np.trace(a.T @ b)) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def _pose_delta(a: Transform, b: Transform) -> dict:
    if a.from_frame != b.from_frame or a.to_frame != b.to_frame:
        raise ValueError("poses must share the same from/to frames")
    return {
        "translation_m": float(np.linalg.norm(a.translation - b.translation)),
        "rotation_deg": _rotation_delta_deg(a.rotation, b.rotation),
    }


@dataclass(frozen=True)
class ViewPoseInfo:
    commanded_pose: Transform
    actual_pose: Transform
    actual_from_commanded: dict
    moved_from_previous: dict | None
    warmup_updates: int

    def as_dict(self) -> dict:
        return {
            "commanded_pose": self.commanded_pose.as_dict(),
            "actual_pose": self.actual_pose.as_dict(),
            "actual_from_commanded": self.actual_from_commanded,
            "moved_from_previous": self.moved_from_previous,
            "warmup_updates": self.warmup_updates,
        }


class MultiViewCameraController:
    """Teleport and verify a single ``RGBDCamera`` for a sequence of views."""

    def __init__(
        self,
        app,
        camera: RGBDCamera,
        *,
        warmup_updates: int = 5,
        max_capture_updates: int = 300,
        min_translation_change_m: float = 1e-4,
        min_rotation_change_deg: float = 1e-3,
    ) -> None:
        if warmup_updates < 0:
            raise ValueError("warmup_updates must be non-negative")
        self.app = app
        self.camera = camera
        self.warmup_updates = int(warmup_updates)
        self.max_capture_updates = int(max_capture_updates)
        self.min_translation_change_m = float(min_translation_change_m)
        self.min_rotation_change_deg = float(min_rotation_change_deg)
        self._previous_pose: Transform | None = None

    @property
    def previous_pose(self) -> Transform | None:
        return self._previous_pose

    def _commanded_pose(self, view: ViewSpec) -> Transform:
        rotation_world_from_usd = look_at_rotation(
            view.eye_world_m,
            view.target_world_m,
            up=view.up_world_m,
        )
        # ``look_at_rotation`` is expressed in the USD camera frame
        # (+X right, +Y up, -Z forward).  The public pose is optical
        # (+X right, +Y down, +Z forward), so apply the explicit 180 deg
        # rotation about X instead of comparing mismatched conventions.
        rotation = rotation_world_from_usd @ usd_from_optical().rotation
        return Transform(
            rotation=rotation,
            translation=np.asarray(view.eye_world_m, dtype=np.float64),
            from_frame=CAMERA_OPTICAL_FRAME,
            to_frame=WORLD_FRAME,
        )

    def apply_view(self, view: ViewSpec) -> ViewPoseInfo:
        commanded = self._commanded_pose(view)
        self.camera.set_world_pose(
            view.eye_world_m,
            view.target_world_m,
            up_world=view.up_world_m,
        )
        for _ in range(self.warmup_updates):
            self.app.update()

        actual = self.camera.refresh()
        actual_from_commanded = _pose_delta(commanded, actual)
        moved = None if self._previous_pose is None else _pose_delta(self._previous_pose, actual)

        if actual_from_commanded["translation_m"] > 1e-5:
            raise RuntimeError(
                f"{view.view_id}: camera pose translation error "
                f"{actual_from_commanded['translation_m']:.3e} m"
            )
        if actual_from_commanded["rotation_deg"] > 1e-3:
            raise RuntimeError(
                f"{view.view_id}: camera pose rotation error "
                f"{actual_from_commanded['rotation_deg']:.3e} deg"
            )
        if self._previous_pose is not None:
            if moved["translation_m"] < self.min_translation_change_m and moved[
                "rotation_deg"
            ] < self.min_rotation_change_deg:
                raise RuntimeError(
                    f"{view.view_id}: camera did not move from the previous view "
                    f"(translation={moved['translation_m']:.3e} m, "
                    f"rotation={moved['rotation_deg']:.3e} deg)"
                )

        self._previous_pose = actual
        return ViewPoseInfo(
            commanded_pose=commanded,
            actual_pose=actual,
            actual_from_commanded=actual_from_commanded,
            moved_from_previous=moved,
            warmup_updates=self.warmup_updates,
        )

    def capture_view(
        self,
        view: ViewSpec,
        *,
        frame_id: str,
        max_updates: int | None = None,
    ) -> tuple[RGBDFrame, ViewPoseInfo, dict]:
        pose_info = self.apply_view(view)
        frame, capture_info = capture_frame(
            self.app,
            self.camera,
            frame_id=frame_id,
            max_updates=self.max_capture_updates if max_updates is None else int(max_updates),
        )

        after_capture = self.camera.refresh()
        drift = _pose_delta(pose_info.actual_pose, after_capture)
        if drift["translation_m"] > 1e-5 or drift["rotation_deg"] > 1e-3:
            raise RuntimeError(
                f"{view.view_id}: camera moved during capture: {drift}"
            )
        if frame.camera_pose.matrix().shape != (4, 4):
            raise RuntimeError("invalid camera pose in captured frame")

        return frame, pose_info, {
            "capture": capture_info,
            "pose_after_capture": after_capture.as_dict(),
            "pose_drift_during_capture": drift,
        }
