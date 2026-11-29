"""Minimal, dependency-free URDF chain parser and forward kinematics.

Only the subset needed by the UR10e arm is implemented: fixed and revolute
joints, URDF ``origin`` rpy/xyz, and a single serial chain from ``base_link``
to the tool link.  No Isaac Sim or SciPy dependency.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from ..transforms import Transform

DEFAULT_UR10E_URDF = Path(
    r"D:\isaac\sim62\Lib\site-packages\isaacsim\extsDeprecated"
    r"\isaacsim.robot_motion.motion_generation\motion_policy_configs"
    r"\universal_robots\ur10e\ur10e.urdf"
)


@dataclass(frozen=True)
class JointSpec:
    name: str
    type: str
    parent: str
    child: str
    xyz: tuple[float, float, float]
    rpy: tuple[float, float, float]
    axis: tuple[float, float, float] | None
    lower: float | None
    upper: float | None


def _vec(text: str | None) -> tuple[float, float, float]:
    if not text:
        return (0.0, 0.0, 0.0)
    parts = [float(x) for x in text.replace(",", " ").split()]
    if len(parts) != 3:
        raise ValueError(f"expected 3 values, got {text!r}")
    return (parts[0], parts[1], parts[2])


def _rpy_matrix(rpy: tuple[float, float, float]) -> np.ndarray:
    roll, pitch, yaw = rpy
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def _axis_rotation(axis: Iterable[float], angle: float) -> np.ndarray:
    a = np.asarray(tuple(axis), dtype=np.float64)
    n = np.linalg.norm(a)
    if n == 0.0:
        raise ValueError("joint axis must be non-zero")
    a = a / n
    c, s = math.cos(angle), math.sin(angle)
    x, y, z = a
    return np.array(
        [
            [c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
            [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
            [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)],
        ],
        dtype=np.float64,
    )


def parse_urdf(
    path: str | Path = DEFAULT_UR10E_URDF,
    *,
    base_link: str = "base_link",
    tool_link: str = "wrist_3_link",
) -> tuple[list[JointSpec], np.ndarray]:
    """Return the serial chain base->tool and the base world transform.

    The final ``np.ndarray`` is ``T_world_from_base`` at the URDF base pose
    (identity here; the simulator mount is applied separately).
    """
    root = ET.parse(Path(path)).getroot()
    joints: dict[str, JointSpec] = {}
    child_to_joint: dict[str, JointSpec] = {}
    for elem in root.findall("joint"):
        name = elem.attrib["name"]
        jtype = elem.attrib["type"]
        parent = elem.find("parent").attrib["link"]
        child = elem.find("child").attrib["link"]
        origin = elem.find("origin")
        xyz = _vec(origin.attrib.get("xyz") if origin is not None else None)
        rpy = _vec(origin.attrib.get("rpy") if origin is not None else None)
        axis_elem = elem.find("axis")
        axis = _vec(axis_elem.attrib.get("xyz")) if axis_elem is not None else None
        limit = elem.find("limit")
        lower = float(limit.attrib["lower"]) if limit is not None and "lower" in limit.attrib else None
        upper = float(limit.attrib["upper"]) if limit is not None and "upper" in limit.attrib else None
        spec = JointSpec(name, jtype, parent, child, xyz, rpy, axis, lower, upper)
        joints[name] = spec
        child_to_joint[child] = spec

    if tool_link not in child_to_joint:
        raise ValueError(f"tool link {tool_link!r} not found")
    chain_rev: list[JointSpec] = []
    link = tool_link
    while link != base_link:
        joint = child_to_joint.get(link)
        if joint is None:
            raise ValueError(f"no joint connects {link!r} back to {base_link!r}")
        chain_rev.append(joint)
        link = joint.parent
    chain = list(reversed(chain_rev))
    return chain, np.eye(4, dtype=np.float64)


def _joint_origin(spec: JointSpec) -> np.ndarray:
    m = np.eye(4, dtype=np.float64)
    m[:3, :3] = _rpy_matrix(spec.rpy)
    m[:3, 3] = spec.xyz
    return m


class UrdfChain:
    """Serial URDF chain with revolute joints and a fixed tool frame."""

    def __init__(self, chain: list[JointSpec], *, base_frame: str, tool_frame: str):
        self.chain = chain
        self.base_frame = base_frame
        self.tool_frame = tool_frame
        self.revolute = [j for j in chain if j.type == "revolute"]
        self.joint_names = [j.name for j in self.revolute]
        self.lower = np.array([j.lower if j.lower is not None else -math.pi for j in self.revolute])
        self.upper = np.array([j.upper if j.upper is not None else math.pi for j in self.revolute])

    def fk_matrix(self, q: Iterable[float]) -> np.ndarray:
        values = np.asarray(tuple(q), dtype=np.float64)
        if values.shape != (len(self.revolute),):
            raise ValueError(f"expected {len(self.revolute)} joint values, got {values.shape}")
        if not np.all(np.isfinite(values)):
            raise ValueError("joint values must be finite")
        if np.any(values < self.lower - 1e-9) or np.any(values > self.upper + 1e-9):
            raise ValueError("joint value outside URDF limits")

        t = np.eye(4, dtype=np.float64)
        i = 0
        for joint in self.chain:
            t = t @ _joint_origin(joint)
            if joint.type == "revolute":
                t = t @ self._revolute_matrix(joint, values[i])
                i += 1
        return t

    @staticmethod
    def _revolute_matrix(joint: JointSpec, angle: float) -> np.ndarray:
        m = np.eye(4, dtype=np.float64)
        m[:3, :3] = _axis_rotation(joint.axis or (0.0, 0.0, 1.0), angle)
        return m

    def fk(self, q: Iterable[float]) -> Transform:
        return Transform.from_matrix(
            self.fk_matrix(q),
            from_frame=self.tool_frame,
            to_frame=self.base_frame,
        )


def load_ur10e_chain(
    path: str | Path = DEFAULT_UR10E_URDF,
    *,
    base_link: str = "base_link",
    tool_link: str = "wrist_3_link",
) -> UrdfChain:
    chain, _ = parse_urdf(path, base_link=base_link, tool_link=tool_link)
    return UrdfChain(chain, base_frame=base_link, tool_frame=tool_link)
