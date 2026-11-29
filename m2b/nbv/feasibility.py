"""Candidate feasibility: IK, joint limits, coarse body/map collision and reach."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from rgbd_recon.robot.camera_mount import tool_from_camera_optical
from rgbd_recon.robot.ik import solve_ik
from rgbd_recon.robot.urdf_chain import UrdfChain
from rgbd_recon.transforms import Transform

from ..mapping.voxel_map import SURFACE, VoxelMap
from .candidates import ViewCandidate


@dataclass(frozen=True)
class FeasibilityConfig:
    position_tolerance_m: float = 0.005
    rotation_tolerance_deg: float = 0.5
    min_clearance_m: float = 0.04
    min_camera_clearance_m: float = 0.12
    body_check: bool = True
    max_arm_joint_delta_rad: float = 2.8


@dataclass
class FeasibleView:
    ok: bool
    q_goal: np.ndarray | None
    reason: str
    position_error_m: float
    rotation_error_deg: float
    arm_cost_rad: float
    clearance_m: float
    collision: bool
    camera_clearance_m: float = 0.0


def _surface_tree(map: VoxelMap) -> cKDTree | None:
    flat = np.flatnonzero(map.state == SURFACE)
    if flat.size == 0:
        return None
    return cKDTree(map._centres(flat))


def check_candidate(
    candidate: ViewCandidate,
    *,
    chain: UrdfChain,
    current_q: np.ndarray,
    map: VoxelMap,
    world_from_base: Transform,
    config: FeasibilityConfig | None = None,
) -> FeasibleView:
    """Check one candidate against the current map and arm state."""
    cfg = config or FeasibilityConfig()
    tool_from_cam = tool_from_camera_optical()
    world_from_tool = candidate.camera_pose.compose(tool_from_cam.inverse())
    target_base_from_tool = world_from_base.inverse().compose(world_from_tool)
    ik = solve_ik(
        chain,
        target_base_from_tool,
        initial_q=current_q,
        position_tolerance_m=cfg.position_tolerance_m,
        rotation_tolerance_deg=cfg.rotation_tolerance_deg,
    )
    if not ik.ok or ik.q is None:
        return FeasibleView(False, None, "ik_failed", ik.position_error_m, ik.rotation_error_deg, float("inf"), 0.0, False)
    q = np.asarray(ik.q, dtype=np.float64)
    delta = float(np.linalg.norm(q - np.asarray(current_q, dtype=np.float64)))
    if delta > cfg.max_arm_joint_delta_rad:
        return FeasibleView(False, q, "arm_motion_too_large", ik.position_error_m, ik.rotation_error_deg, delta, 0.0, False)

    clearance = float("inf")
    collision = False
    camera_clearance = float("inf")
    if cfg.body_check:
        tree = _surface_tree(map)
        if tree is not None:
            cam = np.asarray(candidate.camera_pose.translation, dtype=np.float64).reshape(1, 3)
            camera_clearance = float(tree.query(cam, k=1)[0][0])
            if camera_clearance < cfg.min_camera_clearance_m:
                return FeasibleView(
                    False, q, "camera_too_close", ik.position_error_m,
                    ik.rotation_error_deg, delta, 0.0, False, camera_clearance,
                )
            pts = _coarse_arm_points(chain, q, world_from_base)
            if pts.shape[0]:
                d, _ = tree.query(pts, k=1)
                clearance = float(np.min(d))
                collision = clearance < cfg.min_clearance_m
    if collision:
        return FeasibleView(False, q, "arm_collision", ik.position_error_m, ik.rotation_error_deg, delta, clearance, True, camera_clearance)
    return FeasibleView(True, q, "ok", ik.position_error_m, ik.rotation_error_deg, delta, clearance, False, camera_clearance)


def _coarse_arm_points(chain: UrdfChain, q: np.ndarray, world_from_base: Transform) -> np.ndarray:
    """A few FK points along the arm; a cheap proxy, not a full mesh SDF."""
    try:
        frames = chain.fk_frames(q)
    except AttributeError:
        # UrdfChain.fk_frames is optional; fall back to the wrist only.
        return np.asarray([world_from_base.compose(chain.fk(q)).translation], dtype=np.float64)
    pts = []
    for T in frames:
        pts.append(world_from_base.compose(T).translation)
    return np.asarray(pts, dtype=np.float64)
