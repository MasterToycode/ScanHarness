"""Rigid transforms with explicit source and destination frames.

Conventions used everywhere in this package
-------------------------------------------
* A transform object named ``T_a_from_b`` maps points expressed in frame *b*
  into frame *a*::

      p_a = R_a_from_b @ p_b + t_a_from_b

  The dataclass fields are therefore ``rotation`` == ``R_a_from_b`` and
  ``translation`` == ``t_a_from_b``, with ``from_frame == "b"`` and
  ``to_frame == "a"``.
* Quaternions are **wxyz** (scalar first), the same order Isaac Sim uses.
* ``compose`` follows matrix multiplication::

      T_a_from_c = T_a_from_b.compose(T_b_from_c)

* Frames:
  - ``world``: Isaac Sim stage world frame (metres, Z up, right handed).
  - ``camera_usd``: USD camera frame, +X right, +Y up, **-Z forward**.
  - ``camera_optical``: OpenCV optical frame, +X right, +Y down, **+Z forward**.

The conversion between the last two is ``diag(1, -1, -1)`` and is exposed as
:func:`usd_from_optical`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

WORLD_FRAME = "world"
CAMERA_USD_FRAME = "camera_usd"
CAMERA_OPTICAL_FRAME = "camera_optical"

_EPS = 1e-9
_ORTHO_ATOL = 1e-6


def as_vec3(value, name: str) -> np.ndarray:
    """Return *value* as a finite float64 vector of shape ``(3,)``."""
    vec = np.asarray(value, dtype=np.float64)
    if vec.shape != (3,):
        raise ValueError(f"{name} must have shape (3,), got {vec.shape}")
    if not np.all(np.isfinite(vec)):
        raise ValueError(f"{name} contains non-finite values: {vec}")
    return vec


def normalize(vector, name: str = "vector") -> np.ndarray:
    """Return the unit vector along *vector*."""
    vec = as_vec3(vector, name)
    norm = float(np.linalg.norm(vec))
    if norm < _EPS:
        raise ValueError(f"{name} has zero length")
    return vec / norm


def matrix_from_quaternion_wxyz(quaternion) -> np.ndarray:
    """Rotation matrix of a **wxyz** quaternion (active rotation)."""
    quat = np.asarray(quaternion, dtype=np.float64)
    if quat.shape != (4,):
        raise ValueError(f"quaternion must have shape (4,), got {quat.shape}")
    norm = float(np.linalg.norm(quat))
    if norm < _EPS:
        raise ValueError("quaternion has zero norm")
    w, x, y, z = quat / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def quaternion_wxyz_from_matrix(rotation) -> np.ndarray:
    """Unit **wxyz** quaternion of a rotation matrix, with ``w >= 0``."""
    rot = np.asarray(rotation, dtype=np.float64)
    if rot.shape != (3, 3):
        raise ValueError(f"rotation must have shape (3, 3), got {rot.shape}")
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
    quat = np.array([w, x, y, z], dtype=np.float64)
    quat /= np.linalg.norm(quat)
    if quat[0] < 0.0:
        quat = -quat
    return quat


def look_at_rotation(eye, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """USD camera rotation whose local **-Z** axis looks from *eye* to *target*.

    Returns ``R_world_from_camera_usd`` with columns ``[right, up, backward]``.
    """
    eye_vec = as_vec3(eye, "eye")
    target_vec = as_vec3(target, "target")
    up_vec = normalize(up, "up")
    forward = normalize(target_vec - eye_vec, "target - eye")
    right = np.cross(forward, up_vec)
    right_norm = float(np.linalg.norm(right))
    if right_norm < 1e-8:
        raise ValueError("up vector is parallel to the view direction")
    right /= right_norm
    camera_up = np.cross(-forward, right)
    return np.column_stack((right, camera_up, -forward))


def usd_from_optical() -> "Transform":
    """``T_camera_usd_from_camera_optical``: optical (+Y down, +Z forward) -> USD (+Y up, -Z forward)."""
    return Transform(
        rotation=np.diag([1.0, -1.0, -1.0]),
        translation=np.zeros(3, dtype=np.float64),
        from_frame=CAMERA_OPTICAL_FRAME,
        to_frame=CAMERA_USD_FRAME,
    )


@dataclass(frozen=True, eq=False)
class Transform:
    """Rigid transform ``p_to = R_to_from @ p_from + t_to_from``.

    ``rotation`` must be a proper rotation (orthonormal, ``det=+1``).
    """

    rotation: np.ndarray
    translation: np.ndarray
    from_frame: str
    to_frame: str = field(default=WORLD_FRAME)

    def __post_init__(self) -> None:
        rot = np.array(self.rotation, dtype=np.float64, copy=True)
        trans = np.array(self.translation, dtype=np.float64, copy=True)
        if rot.shape != (3, 3):
            raise ValueError(f"rotation must have shape (3, 3), got {rot.shape}")
        if trans.shape != (3,):
            raise ValueError(f"translation must have shape (3,), got {trans.shape}")
        if not np.all(np.isfinite(rot)) or not np.all(np.isfinite(trans)):
            raise ValueError("transform contains non-finite values")
        if not np.allclose(rot @ rot.T, np.eye(3), atol=_ORTHO_ATOL):
            raise ValueError("rotation is not orthonormal")
        if not math.isclose(float(np.linalg.det(rot)), 1.0, abs_tol=_ORTHO_ATOL):
            raise ValueError("rotation must have determinant +1 (no reflection)")
        if not isinstance(self.from_frame, str) or not self.from_frame:
            raise ValueError("from_frame must be a non-empty string")
        if not isinstance(self.to_frame, str) or not self.to_frame:
            raise ValueError("to_frame must be a non-empty string")
        if self.from_frame == self.to_frame:
            if not (np.allclose(rot, np.eye(3), atol=_ORTHO_ATOL) and np.allclose(trans, 0.0, atol=_ORTHO_ATOL)):
                raise ValueError("from_frame == to_frame is only allowed for the identity transform")
        rot.setflags(write=False)
        trans.setflags(write=False)
        object.__setattr__(self, "rotation", rot)
        object.__setattr__(self, "translation", trans)

    @classmethod
    def identity(cls, frame: str = WORLD_FRAME) -> "Transform":
        return cls(np.eye(3), np.zeros(3), frame, frame)

    @classmethod
    def from_matrix(cls, matrix, from_frame: str, to_frame: str) -> "Transform":
        mat = np.asarray(matrix, dtype=np.float64)
        if mat.shape != (4, 4):
            raise ValueError(f"matrix must have shape (4, 4), got {mat.shape}")
        if not np.allclose(mat[3], [0.0, 0.0, 0.0, 1.0], atol=_ORTHO_ATOL):
            raise ValueError(f"last matrix row must be [0, 0, 0, 1], got {mat[3]}")
        return cls(mat[:3, :3], mat[:3, 3], from_frame, to_frame)

    @classmethod
    def from_translation(cls, translation, from_frame: str, to_frame: str) -> "Transform":
        return cls(np.eye(3), as_vec3(translation, "translation"), from_frame, to_frame)

    @classmethod
    def from_rotation(cls, rotation, from_frame: str, to_frame: str) -> "Transform":
        return cls(rotation, np.zeros(3), from_frame, to_frame)

    def matrix(self) -> np.ndarray:
        """Return the 4x4 homogeneous matrix ``[[R, t], [0, 1]]``."""
        mat = np.eye(4, dtype=np.float64)
        mat[:3, :3] = self.rotation
        mat[:3, 3] = self.translation
        return mat

    def apply(self, points) -> np.ndarray:
        """Map points from ``from_frame`` to ``to_frame`` (float64, no in-place edits)."""
        pts = np.asarray(points, dtype=np.float64)
        if pts.shape[-1:] != (3,):
            raise ValueError(f"points must have a trailing dimension of 3, got {pts.shape}")
        return pts @ self.rotation.T + self.translation

    def inverse(self) -> "Transform":
        rot_t = self.rotation.T
        return Transform(rot_t, -(rot_t @ self.translation), self.to_frame, self.from_frame)

    def compose(self, other: "Transform") -> "Transform":
        """Return ``self @ other``, i.e. map ``other.from_frame`` -> ``self.to_frame``."""
        if not isinstance(other, Transform):
            raise TypeError("other must be a Transform")
        if other.to_frame != self.from_frame:
            raise ValueError(
                f"cannot compose {other.from_frame}->{other.to_frame} with "
                f"{self.from_frame}->{self.to_frame}"
            )
        return Transform(
            self.rotation @ other.rotation,
            self.rotation @ other.translation + self.translation,
            other.from_frame,
            self.to_frame,
        )

    def __matmul__(self, other: "Transform") -> "Transform":
        return self.compose(other)

    def as_dict(self) -> dict:
        quat = quaternion_wxyz_from_matrix(self.rotation)
        return {
            "convention": "p_to = rotation_to_from @ p_from + translation_to_from_m",
            "from_frame": self.from_frame,
            "to_frame": self.to_frame,
            "rotation_to_from": self.rotation.tolist(),
            "translation_to_from_m": self.translation.tolist(),
            "matrix_to_from": self.matrix().tolist(),
            "quaternion_wxyz_to_from": quat.tolist(),
        }

    def __repr__(self) -> str:
        return (
            f"Transform({self.from_frame}->{self.to_frame}, "
            f"t={np.array2string(self.translation, precision=4)})"
        )
