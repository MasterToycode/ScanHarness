"""Canonical robot-state fingerprint and UNKNOWN semantics.

A fingerprint is a *derived* identity (not one of the seven versions).  It is
computed from normalised values so that two semantically identical states hash
equally: metres/radians, 1e-6 quantisation, fixed URDF joint order, wxyz
quaternions normalised with ``w >= 0``.

If a required field is missing or non-finite the fingerprint is ``UNKNOWN`` with
``digest=None``.  Callers must treat UNKNOWN as "not fresh" and must never
substitute ``0`` or a default pose.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .contracts import StateFingerprint, canonical_json, sha256_hex

DEFAULT_JOINT_ORDER = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)
QUANTUM = 1e-6


def _q(value: float) -> float:
    return round(float(value) / QUANTUM) * QUANTUM


def _finite(values: Iterable[float]) -> bool:
    return all(math.isfinite(float(v)) for v in values)


def quaternion_from_matrix(matrix: Any) -> tuple[float, float, float, float] | None:
    try:
        m = np.asarray(matrix, dtype=np.float64)
    except Exception:
        return None
    if m.shape != (4, 4) or not np.all(np.isfinite(m)):
        return None
    rot = m[:3, :3]
    trace = float(np.trace(rot))
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (rot[2, 1] - rot[1, 2]) / s
        y = (rot[0, 2] - rot[2, 0]) / s
        z = (rot[1, 0] - rot[0, 1]) / s
    elif rot[0, 0] > rot[1, 1] and rot[0, 0] > rot[2, 2]:
        s = math.sqrt(1.0 + rot[0, 0] - rot[1, 1] - rot[2, 2]) * 2.0
        w = (rot[2, 1] - rot[1, 2]) / s
        x = 0.25 * s
        y = (rot[0, 1] + rot[1, 0]) / s
        z = (rot[0, 2] + rot[2, 0]) / s
    elif rot[1, 1] > rot[2, 2]:
        s = math.sqrt(1.0 + rot[1, 1] - rot[0, 0] - rot[2, 2]) * 2.0
        w = (rot[0, 2] - rot[2, 0]) / s
        x = (rot[0, 1] + rot[1, 0]) / s
        y = 0.25 * s
        z = (rot[1, 2] + rot[2, 1]) / s
    else:
        s = math.sqrt(1.0 + rot[2, 2] - rot[0, 0] - rot[1, 1]) * 2.0
        w = (rot[1, 0] - rot[0, 1]) / s
        x = (rot[0, 2] + rot[2, 0]) / s
        y = (rot[1, 2] + rot[2, 1]) / s
        z = 0.25 * s
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm <= 0.0:
        return None
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    if w < 0.0:
        w, x, y, z = -w, -x, -y, -z
    return (w, x, y, z)


class StateFingerprinter:
    def __init__(self, joint_order: Sequence[str] = DEFAULT_JOINT_ORDER) -> None:
        self.joint_order = tuple(str(x) for x in joint_order)

    def fingerprint(
        self,
        *,
        base_pose: Any = None,
        joint_positions: Any = None,
        camera_pose: Any = None,
        observation_valid: bool | None = None,
        depth_valid_ratio: float | None = None,
        decision_step: int | None = None,
        joint_names: Sequence[str] | None = None,
    ) -> StateFingerprint:
        unavailable: list[str] = []
        fields: dict[str, Any] = {}

        base = self._pose(base_pose, "base_pose", unavailable)
        fields["base_pose"] = base

        joints = self._joints(joint_positions, joint_names, unavailable)
        fields["joints"] = joints

        camera = self._pose(camera_pose, "camera_pose", unavailable)
        fields["camera_pose"] = camera

        if observation_valid is None:
            unavailable.append("observation_valid")
            fields["observation_valid"] = None
        else:
            fields["observation_valid"] = bool(observation_valid)
        if depth_valid_ratio is None:
            unavailable.append("depth_valid_ratio")
            fields["depth_valid_ratio"] = None
        else:
            fields["depth_valid_ratio"] = _q(float(depth_valid_ratio))
        fields["decision_step"] = None if decision_step is None else int(decision_step)

        if unavailable:
            return StateFingerprint(status="UNKNOWN", digest=None, fields=fields, unavailable_fields=tuple(unavailable))
        digest = sha256_hex(canonical_json(fields))[:16]
        return StateFingerprint(status="AVAILABLE", digest=digest, fields=fields)

    # ---------------------------------------------------------------- helpers
    def _pose(self, value: Any, name: str, unavailable: list[str]) -> dict[str, Any] | None:
        if value is None:
            unavailable.append(name)
            return None
        matrix = None
        if isinstance(value, Mapping):
            matrix = value.get("matrix_to_from")
        elif hasattr(value, "matrix") and callable(value.matrix):
            try:
                matrix = value.matrix()
            except Exception:
                matrix = None
        else:
            matrix = value
        try:
            arr = np.asarray(matrix, dtype=np.float64)
        except Exception:
            unavailable.append(name)
            return None
        if arr.shape != (4, 4) or not np.all(np.isfinite(arr)):
            unavailable.append(name)
            return None
        quat = quaternion_from_matrix(arr)
        if quat is None:
            unavailable.append(name)
            return None
        return {
            "translation_m": [round(_q(x), 6) for x in arr[:3, 3]],
            "quaternion_wxyz": [round(_q(x), 6) for x in quat],
        }

    def _joints(
        self,
        positions: Any,
        names: Sequence[str] | None,
        unavailable: list[str],
    ) -> list[float] | None:
        if positions is None:
            unavailable.append("joint_positions")
            return None
        try:
            values = [float(x) for x in np.asarray(positions, dtype=np.float64).ravel()]
        except Exception:
            unavailable.append("joint_positions")
            return None
        if not _finite(values):
            unavailable.append("joint_positions")
            return None
        if names is not None:
            mapping = {str(n): v for n, v in zip(names, values)}
            ordered = []
            for joint in self.joint_order:
                if joint not in mapping:
                    unavailable.append(f"joint:{joint}")
                    return None
                ordered.append(_q(mapping[joint]))
            values = ordered
        return [round(v, 6) for v in values]
