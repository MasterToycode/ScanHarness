"""Receding-horizon greedy NBV selection.

Every call re-scores the complete current candidate pool.  There is no stored
schedule and no "next view" cursor.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..mapping.voxel_map import VoxelMap
from ..motion.astar import BaseGrid, BasePath, GridSpec
from .candidates import CandidateConfig, ViewCandidate, generate_candidates
from .feasibility import FeasibilityConfig, FeasibleView, check_candidate
from .scoring import score_views


@dataclass(frozen=True)
class GreedyConfig:
    min_gain: float = 1.0
    epsilon: float = 1e-6
    arm_cost_weight: float = 0.15
    yaw_cost_weight: float = 0.25
    max_ik_candidates: int = 40
    max_gain_candidates: int = 60


@dataclass
class ScoredCandidate:
    candidate: ViewCandidate
    gain: float
    base_path: BasePath
    feasibility: FeasibleView
    motion_cost: float
    score: float


def select_best(
    *,
    map: VoxelMap,
    chain,
    current_q: np.ndarray,
    current_base: object,
    candidate_config: CandidateConfig | None = None,
    greedy_config: GreedyConfig | None = None,
    feasibility_config: FeasibilityConfig | None = None,
    fov_deg: float = 30.2,
    width: int = 320,
    height: int = 240,
    visited_keys=(),
    failed_keys=(),
    grid: BaseGrid | None = None,
    base_from_arm=None,
) -> tuple[ScoredCandidate | None, list[ScoredCandidate]]:
    cfg = greedy_config or GreedyConfig()
    cc = candidate_config or CandidateConfig()
    fc = feasibility_config or FeasibilityConfig()
    candidates = generate_candidates(
        map, config=cc, visited_keys=visited_keys, failed_keys=failed_keys
    )
    if not candidates:
        return None, []
    if grid is None:
        grid = BaseGrid(map.surface_points(), GridSpec())

    poses = np.stack([c.camera_pose.matrix() for c in candidates], axis=0)
    gains = score_views(map, poses, fov_deg, width, height, max_cells=6000)
    order = np.argsort(-gains)[: int(cfg.max_gain_candidates)]
    start_xy = np.asarray(current_base.translation[:2], dtype=np.float64)

    scored: list[ScoredCandidate] = []
    for idx in order:
        c = candidates[int(idx)]
        gain = float(gains[int(idx)])
        if gain < float(cfg.min_gain):
            continue
        path = grid.plan(start_xy, c.base_xy)
        if not path.ok:
            fe = FeasibleView(False, None, "path_unreachable", 0.0, 0.0, 0.0, 0.0, False)
            scored.append(ScoredCandidate(c, gain, path, fe, float("inf"), 0.0))
            continue
        if float(np.linalg.norm(path.points_xy[-1] - c.base_xy)) > 0.10:
            fe = FeasibleView(False, None, "path_unreachable", 0.0, 0.0, 0.0, 0.0, False)
            scored.append(ScoredCandidate(c, gain, path, fe, float("inf"), 0.0))
            continue
        fe = check_candidate(
            c,
            chain=chain,
            current_q=current_q,
            map=map,
            world_from_base=(
                c.base_pose if base_from_arm is None else c.base_pose.compose(base_from_arm)
            ),
            config=fc,
        )
        if not fe.ok:
            scored.append(ScoredCandidate(c, gain, path, fe, float("inf"), 0.0))
            continue
        motion = float(path.length_m) + cfg.arm_cost_weight * float(fe.arm_cost_rad)
        score = gain / (motion + cfg.epsilon)
        scored.append(ScoredCandidate(c, gain, path, fe, motion, score))

    feasible = [s for s in scored if s.feasibility.ok and np.isfinite(s.motion_cost)]
    if not feasible:
        return None, scored
    best = max(feasible, key=lambda s: (s.score, s.gain))
    return best, scored
