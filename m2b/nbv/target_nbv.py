"""M2-B.1 NBV entry point: target-only gain, environment-aware occlusion.

:func:`plan_next_view` is the drop-in successor to
:func:`m2b.nbv.greedy.select_best` for the Target/Environment split.  It keeps
the same decision rule (highest ``gain / (motion + eps)`` among feasible
candidates) and the same ``ScoredCandidate`` payload, so a caller can switch
entry points without touching its bookkeeping.

What changes relative to ``select_best``:

* candidates come from :func:`m2b.nbv.view_pool.generate_view_pool` — the
  low-elevation / underside / both-flank / multi-height lattice rebuilt from
  the current target map;
* information gain counts target frontier only, while environment surface
  (ground, stand, robot) blocks the camera rays — a fuselage voxel standing
  behind the support stand scores zero from a view that cannot see it;
* reachability and arm clearance use the target∪environment occupancy set, so
  the stand is a real obstacle for both the base path and the arm.

Ground truth never enters this module: it reads two :class:`VoxelMap`s built
from labelled depth frames.  GT coverage is evaluated offline.

Implementation note: the existing ``score_views`` and ``check_candidate`` only
ever read ``map.state == SURFACE``, so environment awareness is added by
temporarily ORing the environment surface into the target map's ``state``
(``done = 1``, so an environment voxel can never be frontier or add gain) and
restoring both arrays in ``finally``.  No existing module is modified, and no
copy of the two maps is needed.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

from ..mapping.voxel_map import SURFACE, VoxelMap
from ..motion.astar import BaseGrid, GridSpec
from .candidates import CandidateConfig
from .feasibility import FeasibilityConfig, FeasibleView, check_candidate
from .greedy import ScoredCandidate
from .scoring import score_views
from .view_pool import LowAngleConfig, generate_view_pool


@dataclass(frozen=True)
class TargetNBVConfig:
    """Decision knobs; ``min_gain``/weights match :class:`GreedyConfig`."""

    min_gain: float = 1.0
    epsilon: float = 1e-6
    arm_cost_weight: float = 0.15
    max_gain_candidates: int = 60
    #: Count environment surface as a camera occluder (set False only to
    #: reproduce the M2-B target-only occlusion behaviour for an A/B run).
    use_env_occluders: bool = True
    #: Height band handed to the 2-D base planner: the floor is not an obstacle,
    #: the fuselage underside is.
    obstacle_z_lo_m: float = 0.05
    obstacle_z_hi_m: float = 0.70


@contextmanager
def env_occluders(target_map: VoxelMap, env_map: VoxelMap | None):
    """Temporarily expose the environment surface through ``target_map``.

    Yields ``target_map`` itself so ``score_views``/``check_candidate`` can be
    called unchanged.  Environment voxels get ``state = SURFACE`` (block rays)
    and ``done = 1`` (never frontier, never scored).  Both arrays are restored
    exactly, including on exception.
    """
    if not isinstance(target_map, VoxelMap):
        raise TypeError("target_map must be a VoxelMap")
    if env_map is None:
        yield target_map
        return
    if not isinstance(env_map, VoxelMap):
        raise TypeError("env_map must be a VoxelMap or None")
    if not np.array_equal(env_map.dims, target_map.dims) or not np.allclose(
        env_map.lo, target_map.lo
    ):
        raise ValueError("target_map and env_map must share one voxel grid")
    env_surface = env_map.state == SURFACE
    if not env_surface.any():
        yield target_map
        return
    saved_state = target_map.state.copy()
    saved_done = target_map.done.copy()
    try:
        target_map.state[env_surface] = SURFACE
        target_map.done[env_surface] = 1
        yield target_map
    finally:
        target_map.state[:] = saved_state
        target_map.done[:] = saved_done


def score_target_views(
    target_map: VoxelMap,
    env_map: VoxelMap | None,
    camera_poses_world_optical,
    fov_deg: float,
    width: int,
    height: int,
    *,
    max_cells: int | None = None,
) -> np.ndarray:
    """Target frontier gain with environment occlusion, maps left untouched."""
    with env_occluders(target_map, env_map) as occ:
        return score_views(
            occ,
            camera_poses_world_optical,
            fov_deg,
            width,
            height,
            max_cells=max_cells,
        )


def obstacle_points(
    target_map: VoxelMap,
    env_map: VoxelMap | None,
    *,
    z_lo_m: float = 0.05,
    z_hi_m: float = 0.70,
) -> np.ndarray:
    """Union surface points in a height band (floor excluded, body kept)."""
    if not (np.isfinite(z_lo_m) and np.isfinite(z_hi_m) and z_lo_m < z_hi_m):
        raise ValueError("require finite z_lo_m < z_hi_m")
    chunks = []
    for m in (target_map, env_map):
        if m is None:
            continue
        pts = m.surface_points()
        if pts.size:
            keep = (pts[:, 2] >= float(z_lo_m)) & (pts[:, 2] <= float(z_hi_m))
            chunks.append(pts[keep])
    if not chunks:
        return np.zeros((0, 3), dtype=np.float64)
    return np.concatenate(chunks, axis=0)


def plan_next_view(
    *,
    target_map: VoxelMap,
    env_map: VoxelMap | None = None,
    chain,
    current_q: np.ndarray,
    current_base,
    pool_config: LowAngleConfig | None = None,
    candidate_config: CandidateConfig | None = None,
    nbv_config: TargetNBVConfig | None = None,
    feasibility_config: FeasibilityConfig | None = None,
    fov_deg: float = 30.2,
    width: int = 320,
    height: int = 240,
    visited_keys=(),
    failed_keys=(),
    grid: BaseGrid | None = None,
    base_from_arm=None,
) -> tuple[ScoredCandidate | None, list[ScoredCandidate]]:
    """Pick the next view from the current target map.

    Returns ``(best, scored)`` exactly like ``select_best``: ``best`` is
    ``None`` when no candidate clears ``min_gain`` or all are infeasible, and
    ``scored`` keeps every evaluated candidate with its rejection reason.
    """
    cfg = nbv_config or TargetNBVConfig()
    fc = feasibility_config or FeasibilityConfig()
    candidates = generate_view_pool(
        target_map,
        config=pool_config,
        base_config=candidate_config,
        visited_keys=visited_keys,
        failed_keys=failed_keys,
        env_map=env_map,
    )
    if not candidates:
        return None, []

    if grid is None:
        grid = BaseGrid(
            obstacle_points(
                target_map,
                env_map,
                z_lo_m=cfg.obstacle_z_lo_m,
                z_hi_m=cfg.obstacle_z_hi_m,
            ),
            GridSpec(),
        )

    poses = np.stack([c.camera_pose.matrix() for c in candidates], axis=0)
    gains = score_target_views(
        target_map,
        env_map if cfg.use_env_occluders else None,
        poses,
        fov_deg,
        width,
        height,
        max_cells=6000,
    )
    # Stratified truncation.  A pure global top-K let the largest frontier
    # cluster consume every slot, so the nose/tail/flank candidates never got a
    # feasibility check.  Give every (family, target) bucket a quota first,
    # then fill the remainder by gain.  This is still online ranking; it does
    # not precompute a booklet.
    buckets: dict[tuple[str, int], list[int]] = {}
    for idx, candidate in enumerate(candidates):
        key = (
            str(candidate.metadata.get("family", candidate.kind)),
            int(candidate.metadata.get("target_index", -1)),
        )
        buckets.setdefault(key, []).append(idx)
    for key in buckets:
        buckets[key].sort(key=lambda i: (-float(gains[i]), i))
    quota = max(4, int(cfg.max_gain_candidates) // max(1, len(buckets)))
    order: list[int] = []
    seen: set[int] = set()
    for depth in range(quota):
        for key in sorted(buckets):
            bucket = buckets[key]
            if depth < len(bucket):
                idx = bucket[depth]
                if idx not in seen:
                    seen.add(idx)
                    order.append(idx)
    for idx in np.argsort(-gains):
        if len(order) >= int(cfg.max_gain_candidates):
            break
        if int(idx) not in seen:
            seen.add(int(idx))
            order.append(int(idx))
    order = order[: int(cfg.max_gain_candidates)]
    start_xy = np.asarray(current_base.translation[:2], dtype=np.float64)

    scored: list[ScoredCandidate] = []
    with env_occluders(target_map, env_map) as occupancy:
        for idx in order:
            c = candidates[int(idx)]
            gain = float(gains[int(idx)])
            if gain < float(cfg.min_gain):
                continue
            path = grid.plan(start_xy, c.base_xy)
            if not path.ok or float(np.linalg.norm(path.points_xy[-1] - c.base_xy)) > 0.10:
                scored.append(
                    ScoredCandidate(
                        c,
                        gain,
                        path,
                        FeasibleView(
                            False, None, "path_unreachable", 0.0, 0.0, 0.0, 0.0, False
                        ),
                        float("inf"),
                        0.0,
                    )
                )
                continue
            fe = check_candidate(
                c,
                chain=chain,
                current_q=current_q,
                map=occupancy,
                world_from_base=(
                    c.base_pose
                    if base_from_arm is None
                    else c.base_pose.compose(base_from_arm)
                ),
                config=fc,
            )
            if not fe.ok:
                scored.append(ScoredCandidate(c, gain, path, fe, float("inf"), 0.0))
                continue
            motion = float(path.length_m) + cfg.arm_cost_weight * float(fe.arm_cost_rad)
            scored.append(
                ScoredCandidate(c, gain, path, fe, motion, gain / (motion + cfg.epsilon))
            )

    feasible = [s for s in scored if s.feasibility.ok and np.isfinite(s.motion_cost)]
    if not feasible:
        return None, scored
    return max(feasible, key=lambda s: (s.score, s.gain)), scored
