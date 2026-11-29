"""Target / environment split of the online voxel map (M2-B.1).

Policy-side data contract
-------------------------
Per frame the scan loop hands this module exactly four things:

``depth_m``
    ``(H, W)`` metres, ``distance_to_image_plane`` (same definition as
    :meth:`m2b.mapping.voxel_map.VoxelMap.update`).
``labels``
    ``(H, W)`` integer *class* image: ``0`` ignore, ``1`` target,
    ``2`` environment.
``T_world_from_camera_optical``
    ``4x4`` optical -> world transform.
``K``
    ``3x3`` pinhole intrinsics.

``labels`` is produced by Isaac instance / semantic segmentation of the same
frame (see ``docs/M2B1_MAP_NBV_NOTES.md``).  That is an *observation-level*
annotation, the simulation stand-in for a real semantic-segmentation network:
it says which class the first returning surface of a pixel belongs to, nothing
else.  No ground-truth mesh, GT point sample set, GT camera pose, GT coverage or
precomputed view list is accepted by these signatures.  GT coverage is computed
offline from the saved depth frames and the GT mesh, never here.

Why split the map
-----------------
* **Target map** = fuselage voxels only.  Frontier, information gain and
  ``estimated_coverage()`` are therefore fuselage-only: the ground, a support
  stand or the robot can no longer be "scanned" for gain.
* **Environment map** = ground, support stand, robot, obstacles.  It feeds A*
  (:meth:`TargetEnvMap.astar_grid`), arm/base clearance
  (:meth:`TargetEnvMap.occupancy_map`) and camera line-of-sight occlusion
  (``m2b.nbv.target_nbv.score_target_views``).

Stand occlusion is preserved by construction
--------------------------------------------
A pixel whose first return is the stand has the stand's *depth* and the stand's
*label*.  Masking the target depth image with ``label == 1`` removes that pixel
entirely: no target surface is written and no observation direction is added,
so the fuselage strip hidden behind the stand is never counted as observed.
Whether the fuselage was visible in reality is a GT question and is answered
only by the offline evaluator.

Known limitation: free-space carving
------------------------------------
``VoxelMap.update`` couples "surface from returns" and "free space along rays"
in one call, so each sub-map carves free space from its own class's returns
only.  The decision path never reads free space (occlusion tests ``SURFACE``,
IG counts ``frontier`` and the normal fallback is unreachable for a voxel that
was written with an observation direction), so the split stays decision-neutral;
decoupling it would mean rewriting :class:`VoxelMap`, which is out of scope.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .voxel_map import SURFACE, MapSpec, VoxelMap

CLASS_IGNORE, CLASS_TARGET, CLASS_ENV = 0, 1, 2
CLASS_NAMES = {
    CLASS_IGNORE: "ignore",
    CLASS_TARGET: "target",
    CLASS_ENV: "environment",
}


def class_ids_from_instances(
    instance_ids,
    *,
    target_ids=(),
    env_ids=(),
) -> np.ndarray:
    """Map a raw instance/semantic ID image to the ``0/1/2`` class contract.

    ``instance_ids`` is what an Isaac instance-segmentation annotator returns
    (``idToLabels`` maps those ids to prim paths).  The caller decides which ids
    are fuselage and which are ground/stand/robot; every other id becomes
    ``CLASS_IGNORE`` so a mis-wired mapping shows up as a large ignore count
    instead of silently polluting one of the two maps.
    """
    ids = np.asarray(instance_ids)
    if ids.ndim != 2:
        raise ValueError("instance_ids must have shape (H, W)")
    if ids.dtype.kind not in "iu":
        raise TypeError("instance_ids must be an integer image")
    target = set(int(v) for v in target_ids)
    env = set(int(v) for v in env_ids)
    if not target:
        raise ValueError("target_ids must name at least one instance id")
    overlap = target & env
    if overlap:
        raise ValueError(f"ids {sorted(overlap)} are both target and environment")

    out = np.full(ids.shape, CLASS_IGNORE, dtype=np.uint8)
    out[np.isin(ids, np.fromiter(env, dtype=ids.dtype, count=len(env)))] = CLASS_ENV
    out[np.isin(ids, np.fromiter(target, dtype=ids.dtype, count=len(target)))] = CLASS_TARGET
    return out


@dataclass(frozen=True)
class TargetEnvSplit:
    """One frame split by class: class-masked depth images plus the masks."""

    target_depth: np.ndarray
    env_depth: np.ndarray
    target_mask: np.ndarray
    env_mask: np.ndarray
    n_target_px: int
    n_env_px: int
    n_ignore_px: int
    n_unknown_label_px: int

    def counts(self) -> dict:
        return {
            "n_target_px": self.n_target_px,
            "n_env_px": self.n_env_px,
            "n_ignore_px": self.n_ignore_px,
            "n_unknown_label_px": self.n_unknown_label_px,
        }


def split_depth(depth_m, labels) -> TargetEnvSplit:
    """Split one depth frame by a class image without touching geometry.

    The two returned depth images keep every target/environment pixel at its
    measured depth and set everything else to ``inf``, which
    :meth:`VoxelMap.update` already treats as "no return".  Masking is purely a
    visibility operation: a label can never create a depth value, so it cannot
    invent surface where the sensor saw nothing.
    """
    depth = np.asarray(depth_m)
    if depth.ndim != 2:
        raise ValueError("depth_m must have shape (H, W)")
    lab = np.asarray(labels)
    if lab.shape != depth.shape:
        raise ValueError(
            f"labels shape {lab.shape} does not match depth shape {depth.shape}"
        )
    if lab.dtype.kind not in "iu":
        raise TypeError(
            "labels must be an integer class image "
            f"({CLASS_IGNORE} ignore / {CLASS_TARGET} target / {CLASS_ENV} environment)"
        )

    target = lab == CLASS_TARGET
    env = lab == CLASS_ENV
    unknown = ~(target | env) & (lab != CLASS_IGNORE)
    d = depth.astype(np.float64, copy=False)
    return TargetEnvSplit(
        target_depth=np.where(target, d, np.inf),
        env_depth=np.where(env, d, np.inf),
        target_mask=target,
        env_mask=env,
        n_target_px=int(np.count_nonzero(target)),
        n_env_px=int(np.count_nonzero(env)),
        n_ignore_px=int(np.count_nonzero(~(target | env) & ~unknown)),
        n_unknown_label_px=int(np.count_nonzero(unknown)),
    )


class TargetEnvMap:
    """Two :class:`VoxelMap` instances on one shared voxel grid.

    ``target`` is the only source of scan statistics; ``env`` is the only
    source of obstacles.  The grids are created identical, so flat voxel
    indices and ``state`` arrays are directly comparable and the occupancy view
    can be built without resampling.
    """

    def __init__(self, spec: MapSpec | None = None, bounds=None):
        self.spec = spec if spec is not None else MapSpec()
        if not isinstance(self.spec, MapSpec):
            raise TypeError("spec must be a MapSpec")
        self._bounds = None if bounds is None else np.array(bounds, dtype=np.float64)
        self.target = VoxelMap(self.spec, bounds=self._bounds_arg())
        self.env = VoxelMap(self.spec, bounds=self._bounds_arg())
        if not np.array_equal(self.target.dims, self.env.dims) or not np.allclose(
            self.target.lo, self.env.lo
        ):
            raise RuntimeError("target and environment maps must share one voxel grid")
        self.n_frames = 0
        self.n_target_px = 0
        self.n_env_px = 0

    # ---------------------------------------------------------------- helpers
    def _bounds_arg(self):
        return None if self._bounds is None else self._bounds.copy()

    @property
    def res(self) -> float:
        return self.target.res

    @property
    def dims(self) -> np.ndarray:
        return self.target.dims

    def split(self, depth_m, labels) -> TargetEnvSplit:
        return split_depth(depth_m, labels)

    # ---------------------------------------------------------------- update
    def update(
        self,
        depth_m,
        labels,
        T_world_from_camera_optical,
        K,
    ) -> dict:
        """Merge one labelled depth frame into both maps; returns the deltas.

        Only the target-labelled pixels can become target surface and only the
        environment-labelled pixels can become environment surface.  A pixel
        whose first return is the stand is an environment return, so it cannot
        contribute a target voxel or an observation direction.
        """
        split = split_depth(depth_m, labels)
        target_info = self.target.update(
            split.target_depth, T_world_from_camera_optical, K
        )
        env_info = self.env.update(split.env_depth, T_world_from_camera_optical, K)
        self.n_frames += 1
        self.n_target_px += split.n_target_px
        self.n_env_px += split.n_env_px
        return {
            "frame": self.n_frames,
            **split.counts(),
            "target": target_info,
            "environment": env_info,
            "target_surface": self.target.n_surface,
            "target_done": self.target.n_done,
            "target_frontier": self.target.n_surface - self.target.n_done,
            "target_est_coverage": self.target.estimated_coverage(),
            "env_surface": self.env.n_surface,
        }

    # ---------------------------------------------------------------- queries
    def estimated_coverage(self) -> float:
        """Map-side target coverage ``done / discovered``; not GT coverage."""
        return self.target.estimated_coverage()

    def target_points(self) -> np.ndarray:
        return self.target.surface_points()

    def frontier_cells(self) -> np.ndarray:
        return self.target.frontier_cells()

    def occluders(self) -> tuple[VoxelMap, VoxelMap]:
        """Maps whose ``SURFACE`` set blocks a camera ray (target, environment)."""
        return (self.target, self.env)

    def occupancy_map(self) -> VoxelMap:
        """Snapshot map whose surface set is ``target | environment``.

        For arm/base collision and clearance only: ``state`` and ``done`` are
        filled, ``dirs`` are not, so do not use it for IG scoring or coverage.
        """
        occ = VoxelMap(self.spec, bounds=self._bounds_arg())
        target_surface = self.target.state == SURFACE
        env_surface = self.env.state == SURFACE
        occ.state[target_surface | env_surface] = SURFACE
        occ.done[(target_surface | env_surface) & (
            (self.target.done != 0) | (self.env.done != 0)
        )] = 1
        occ._recount()
        return occ

    def obstacle_points(self, *, z_lo_m: float = 0.05, z_hi_m: float = 0.70) -> np.ndarray:
        """Surface points in a height band, for the 2-D base grid.

        The floor is excluded by ``z_lo_m`` (it is observed geometry, not an
        obstacle).  Low parts of the fuselage are genuine base obstacles, so
        target points inside the band are included.
        """
        if not (np.isfinite(z_lo_m) and np.isfinite(z_hi_m) and z_lo_m < z_hi_m):
            raise ValueError("require finite z_lo_m < z_hi_m")
        chunks = []
        for m in self.occluders():
            pts = m.surface_points()
            if pts.size:
                keep = (pts[:, 2] >= float(z_lo_m)) & (pts[:, 2] <= float(z_hi_m))
                chunks.append(pts[keep])
        if not chunks:
            return np.zeros((0, 3), dtype=np.float64)
        return np.concatenate(chunks, axis=0)

    def astar_grid(self, spec=None, *, z_lo_m: float = 0.05, z_hi_m: float = 0.70):
        """Build a :class:`m2b.motion.astar.BaseGrid` from the environment."""
        from ..motion.astar import BaseGrid

        return BaseGrid(
            self.obstacle_points(z_lo_m=z_lo_m, z_hi_m=z_hi_m), spec=spec
        )

    def chassis_clearance(self, xy, *, z_lo_m: float = 0.05, z_hi_m: float = 0.70) -> float:
        """Horizontal distance from ``xy`` to the nearest obstacle point (m)."""
        xy = np.asarray(xy, dtype=np.float64)
        if xy.shape != (2,):
            raise ValueError("xy must have shape (2,)")
        pts = self.obstacle_points(z_lo_m=z_lo_m, z_hi_m=z_hi_m)
        if pts.shape[0] == 0:
            return float("inf")
        return float(np.min(np.linalg.norm(pts[:, :2] - xy[None, :], axis=1)))

    def summary(self) -> dict:
        return {
            "res": self.res,
            "n_frames": self.n_frames,
            "n_target_px": self.n_target_px,
            "n_env_px": self.n_env_px,
            "target": self.target.summary(),
            "environment": self.env.summary(),
            "target_est_coverage": self.target.estimated_coverage(),
            "gt_in_policy": False,
        }
