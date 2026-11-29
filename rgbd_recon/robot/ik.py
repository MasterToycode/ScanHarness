"""Numerical inverse kinematics for the UR10e chain.

This is deliberately small: SciPy's least-squares solver over the six joint
angles, with URDF limits and multiple deterministic seeds.  It is a kinematic
solver only; collision checking belongs to the motion layer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy.optimize import least_squares

from ..transforms import Transform
from .urdf_chain import UrdfChain


def rotation_geodesic(R_a: np.ndarray, R_b: np.ndarray) -> float:
    """Angle in radians between two rotations."""
    c = (np.trace(R_a.T @ R_b) - 1.0) * 0.5
    return float(np.arccos(np.clip(c, -1.0, 1.0)))


def rotation_error_vector(R_target: np.ndarray, R_current: np.ndarray) -> np.ndarray:
    """Axis-angle vector mapping ``R_current`` to ``R_target``."""
    R_err = R_target @ R_current.T
    cos_angle = (np.trace(R_err) - 1.0) * 0.5
    angle = float(np.arccos(np.clip(cos_angle, -1.0, 1.0)))
    if angle < 1e-12:
        return np.zeros(3)
    axis = np.array(
        [
            R_err[2, 1] - R_err[1, 2],
            R_err[0, 2] - R_err[2, 0],
            R_err[1, 0] - R_err[0, 1],
        ]
    ) / (2.0 * np.sin(angle))
    return axis * angle


@dataclass(frozen=True)
class IkResult:
    ok: bool
    q: np.ndarray | None
    position_error_m: float
    rotation_error_deg: float
    nfev: int
    message: str


def _residual(
    q: np.ndarray,
    chain: UrdfChain,
    target_matrix: np.ndarray,
    rotation_weight: float,
) -> np.ndarray:
    current = chain.fk_matrix(q)
    dp = target_matrix[:3, 3] - current[:3, 3]
    dr = rotation_error_vector(target_matrix[:3, :3], current[:3, :3]) * rotation_weight
    return np.concatenate([dp, dr])


def solve_ik(
    chain: UrdfChain,
    target_base_from_tool: Transform,
    *,
    initial_q: Iterable[float] | None = None,
    position_tolerance_m: float = 5e-4,
    rotation_tolerance_deg: float = 0.05,
    rotation_weight: float = 0.25,
    max_nfev: int = 400,
    seed: int = 0,
) -> IkResult:
    if target_base_from_tool.from_frame != chain.tool_frame:
        raise ValueError(
            f"target from_frame must be {chain.tool_frame!r}, got {target_base_from_tool.from_frame!r}"
        )
    if target_base_from_tool.to_frame != chain.base_frame:
        raise ValueError(
            f"target to_frame must be {chain.base_frame!r}, got {target_base_from_tool.to_frame!r}"
        )

    target = target_base_from_tool.matrix()
    guess = np.zeros(len(chain.revolute)) if initial_q is None else np.asarray(tuple(initial_q), dtype=np.float64)
    if guess.shape != (len(chain.revolute),):
        raise ValueError(f"initial_q must have shape ({len(chain.revolute)},), got {guess.shape}")
    guess = np.clip(guess, chain.lower, chain.upper)
    rng = np.random.default_rng(seed)
    starts = [guess]
    starts.append(np.clip(np.zeros_like(guess), chain.lower, chain.upper))
    for _ in range(3):
        starts.append(rng.uniform(chain.lower, chain.upper))

    best: IkResult | None = None
    for start in starts:
        result = least_squares(
            _residual,
            start,
            bounds=(chain.lower, chain.upper),
            args=(chain, target, rotation_weight),
            max_nfev=max_nfev,
            xtol=1e-12,
            ftol=1e-12,
            gtol=1e-12,
        )
        q = np.asarray(result.x, dtype=np.float64)
        current = chain.fk_matrix(q)
        position_error = float(np.linalg.norm(current[:3, 3] - target[:3, 3]))
        rotation_error = float(np.degrees(rotation_geodesic(target[:3, :3], current[:3, :3])))
        ok = position_error <= position_tolerance_m and rotation_error <= rotation_tolerance_deg
        candidate = IkResult(ok, q if ok else None, position_error, rotation_error, int(result.nfev), str(result.message))
        if best is None or (candidate.ok and not best.ok) or (
            candidate.ok == best.ok and candidate.position_error_m + candidate.rotation_error_deg
            < best.position_error_m + best.rotation_error_deg
        ):
            best = candidate
        if candidate.ok:
            break
    assert best is not None
    return best
