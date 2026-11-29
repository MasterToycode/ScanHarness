"""Information-gain scoring for next-best-view candidates (pure NumPy)."""

from __future__ import annotations

import numpy as np

from ..mapping.voxel_map import SURFACE, UNKNOWN, VoxelMap

_MAX_RAY_STEPS = 200


def _as_poses(camera_poses_world_optical) -> np.ndarray:
    poses = np.asarray(camera_poses_world_optical, dtype=np.float64)
    if poses.ndim == 2:
        poses = poses[None, ...]
    if poses.ndim != 3 or poses.shape[1:] != (4, 4):
        raise ValueError("camera poses must have shape (K, 4, 4) or (4, 4)")
    if not np.all(np.isfinite(poses)):
        raise ValueError("camera poses contain non-finite values")
    return poses


def _intrinsics_from_fov(fov_deg, width, height):
    fov = float(fov_deg)
    if not np.isfinite(fov) or not (0.0 < fov < 180.0):
        raise ValueError("fov_deg must lie strictly between 0 and 180")
    if int(width) <= 0 or int(height) <= 0:
        raise ValueError("width and height must be positive")
    if int(width) != width or int(height) != height:
        raise ValueError("width and height must be integers")
    width, height = int(width), int(height)
    # Vertical FOV, square pixels (fx = fy).
    fy = (height * 0.5) / np.tan(np.radians(fov) * 0.5)
    fx = fy
    # rgbd_recon convention: integer pixel coordinates sit at pixel centres.
    cx = (width - 1) * 0.5
    cy = (height - 1) * 0.5
    return fx, fy, cx, cy


def score_views(
    map: VoxelMap,
    camera_poses_world_optical,
    fov_deg: float,
    width: int,
    height: int,
    *,
    min_depth_m: float = 0.05,
    max_depth_m: float = 20.0,
    max_incidence_deg: float = 75.0,
    max_cells: int | None = None,
    seed: int = 0,
) -> np.ndarray:
    """Predict the information gain of each candidate camera.

    ``camera_poses_world_optical`` are ``(K, 4, 4)`` transforms from the
    camera **optical** frame (``+X right, +Y down, +Z forward``) to world,
    exactly the convention of :meth:`VoxelMap.update`.

    For each candidate this returns the number of currently *frontier* surface
    voxels that are:

    1. inside the image frustum (vertical FOV ``fov_deg``, square pixels);
    2. in the optical-axis depth window ``[min_depth_m, max_depth_m]``;
    3. observed from a direction that would make the voxel *done* (with the
       default ``min_dirs = 2`` this is the same as a direction at least
       ``min_angle`` away from every recorded direction);
    4. in front of the local surface (incidence angle from the outward normal
       no larger than ``max_incidence_deg``);
    5. not occluded by any ``SURFACE`` voxel already in the map.

    With the default ``min_dirs = 2`` a counted voxel also becomes ``done``,
    so the score is the predicted reduction of the frontier.  Only the map is
    read: no ground truth, mesh or target point set enters this function.

    ``max_cells`` caps the number of frontier voxels whose occlusion rays are
    tested per candidate (deterministic subset, ``seed`` controls sampling).
    The returned score is the raw count on that subset.
    """
    if not isinstance(map, VoxelMap):
        raise TypeError("map must be a VoxelMap")
    poses = _as_poses(camera_poses_world_optical)
    scores = np.zeros(poses.shape[0], dtype=np.float64)
    if poses.shape[0] == 0:
        return scores

    fx, fy, cx, cy = _intrinsics_from_fov(fov_deg, width, height)
    width, height = int(width), int(height)
    min_depth = float(min_depth_m)
    max_depth = float(max_depth_m)
    if not (0.0 < min_depth < max_depth):
        raise ValueError("require 0 < min_depth_m < max_depth_m")
    max_inc = float(max_incidence_deg)
    if not (0.0 <= max_inc <= 180.0):
        raise ValueError("max_incidence_deg must lie in [0, 180]")
    cos_max_inc = float(np.cos(np.radians(max_inc)))
    if max_cells is not None:
        max_cells = int(max_cells)
        if max_cells < 1:
            raise ValueError("max_cells must be >= 1 when given")

    frontier = map._frontier_flat()
    if frontier.size == 0:
        return scores
    cells = map._centres(frontier)
    dirs = np.asarray(map.dirs[frontier], dtype=np.uint32)
    res = float(map.res)
    near = float(map.spec.near)
    rng = np.random.default_rng(int(seed))

    for i, pose in enumerate(poses):
        R, eye = pose[:3, :3], pose[:3, 3]
        pc = (cells - eye) @ R             # camera-frame coordinates
        z = pc[:, 2]
        safe_z = np.where(z > 0.0, z, 1.0)
        u = fx * pc[:, 0] / safe_z + cx
        v = fy * pc[:, 1] / safe_z + cy
        vis = (
            (z > near)
            & (z >= min_depth)
            & (z <= max_depth)
            & (u >= 0.0)
            & (u < width)
            & (v >= 0.0)
            & (v < height)
        )
        sel = np.flatnonzero(vis)
        if sel.size == 0:
            continue

        # Direction from voxel to candidate.  A cell scores only if adding
        # this direction actually completes its ``min_dirs`` requirement.
        dvec = eye[None, :] - cells[sel]
        dvec /= np.maximum(np.linalg.norm(dvec, axis=1, keepdims=True), 1e-12)
        di = np.argmax(dvec @ map.DIR.T, axis=1)
        candidate_bits = np.left_shift(np.uint32(1), di.astype(np.uint32))
        new_masks = dirs[sel] | candidate_bits
        would_done = map._done_from_masks(new_masks) & (
            map.done[frontier[sel]] == 0
        )
        sel = sel[would_done]
        if sel.size == 0:
            continue
        dvec = dvec[would_done]

        # Incidence angle from the map-estimated outward normal.
        normals = map.surface_normals(cells[sel])
        cos_inc = np.einsum("ij,ij->i", normals, dvec)
        keep = cos_inc >= cos_max_inc
        sel = sel[keep]
        if sel.size == 0:
            continue

        if max_cells is not None and sel.size > max_cells:
            chosen = rng.choice(sel.size, size=max_cells, replace=False)
            chosen.sort()
            sel = sel[chosen]
        if sel.size == 0:
            continue

        target_flat = frontier[sel]
        delta = cells[sel] - eye
        dist = np.linalg.norm(delta, axis=1)
        nd = delta / np.maximum(dist[:, None], 1e-12)
        nsteps = np.clip(
            np.floor((dist - 1.5 * res) / res).astype(np.int64),
            0,
            _MAX_RAY_STEPS,
        )
        max_steps = int(nsteps.max()) if nsteps.size else 0
        good = np.ones(sel.size, dtype=bool)
        if max_steps > 0:
            step_t = (np.arange(max_steps, dtype=np.float64) + 0.5) * res
            chunk = max(1, int(2_000_000 // max_steps))
            for start in range(0, sel.size, chunk):
                sl = slice(start, min(start + chunk, sel.size))
                pos = eye + nd[sl, None, :] * step_t[None, :, None]
                flat, ok = map._flat(pos)
                ok &= np.arange(max_steps)[None, :] < nsteps[sl, None]
                occupied = np.zeros(flat.shape, dtype=bool)
                occupied[ok] = map.state[flat[ok]] == SURFACE
                occupied &= flat != target_flat[sl, None]
                good[sl] = ~occupied.any(axis=1)

        scores[i] = float(np.count_nonzero(good))

    return scores


def unknown_shell(map: VoxelMap) -> tuple[np.ndarray, np.ndarray]:
    """UNKNOWN voxels touching a SURFACE voxel, with one adjacent surface index.

    This is the set a view can *discover*: an unknown voxel that already has a
    surface neighbour is where the target's own surface is most likely to
    continue.  Unknown space far from any surface is not target surface, which
    is why free-unknown gain is discounted elsewhere in the pipeline.

    Returns ``(shell_flat, neighbour_surface_flat)``; both are empty when the map
    has no surface yet.
    """

    surface = np.flatnonzero(map.state == SURFACE)
    if surface.size == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    ijk = map._ijk(surface)
    # The map's own grid, never the surface's bounding box: ``_ijk``/``_flat``
    # decode and encode with ``map._dims`` (``ix*dny + iy*dz + iz``), so a
    # local box would turn every ``flat`` below into an unrelated voxel -- the
    # shell would land in empty space metres away from the object instead of
    # around it.
    dims = map._dims
    flats: list[np.ndarray] = []
    hosts: list[np.ndarray] = []
    for axis in range(3):
        for delta in (-1, 1):
            shifted = ijk.copy()
            shifted[:, axis] += delta
            inside = (shifted[:, axis] >= 0) & (shifted[:, axis] < dims[axis])
            if not np.any(inside):
                continue
            flat = np.ravel_multi_index(shifted[inside].T, tuple(int(v) for v in dims))
            unknown = map.state[flat] == UNKNOWN
            if np.any(unknown):
                flats.append(flat[unknown])
                hosts.append(surface[inside][unknown])
    if not flats:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    flat_all = np.concatenate(flats)
    host_all = np.concatenate(hosts)
    # One representative surface neighbour per unknown voxel: duplicates would
    # otherwise inflate the count and the normal test.
    uniq, first = np.unique(flat_all, return_index=True)
    return uniq.astype(np.int64), host_all[first].astype(np.int64)


def score_discovery_views(
    map: VoxelMap,
    camera_poses_world_optical,
    fov_deg: float,
    width: int,
    height: int,
    *,
    min_depth_m: float = 0.05,
    max_depth_m: float = 20.0,
    max_incidence_deg: float = 80.0,
    max_cells: int | None = None,
    max_shell_cells: int = 40000,
    seed: int = 0,
) -> np.ndarray:
    """Predict how much *new* target surface each candidate view would reveal.

    ``score_views`` above predicts **completion**: frontier voxels that would
    reach their direction quota.  That is a different quantity from discovery —
    the number of never-observed voxels that would be seen for the first time —
    and the two diverge on compact objects, where a view can promise many
    completions and reveal nothing new.  This function predicts the latter.

    A voxel counts when it is

    1. UNKNOWN and 6-adjacent to a SURFACE voxel (see :func:`unknown_shell`);
    2. inside the frustum and in the optical-axis depth window;
    3. seen at an incidence angle of at most ``max_incidence_deg`` from the
       adjacent surface voxel's normal (the shell voxel's own normal is
       undefined because it has never been observed), except for rim voxels,
       which are laterally adjacent and are judged by their own offset
       direction instead -- the host's face normal says nothing about a side
       face, and using it rejected every rim at grazing incidence;
    4. not occluded by a SURFACE voxel already in the map, marching at half a
       voxel per step and stopping half a voxel short of the shell voxel, so a
       one-voxel-thick occluder cannot slip between samples.

    Only the map is read.  ``max_cells`` caps the occlusion rays per candidate
    (deterministic subset) and ``max_shell_cells`` caps the shell itself so a
    huge map cannot stall the pool; both truncations make the score a lower
    bound, which is the honest direction for a gain estimate.

    ``max_incidence_deg`` defaults to 80 while ``score_views`` uses 75: a grazing
    first sighting still reveals geometry (the constraint is depth validity, not
    completion), and ``score_views`` needs the steeper angle because it is
    claiming a voxel is *finished*.  This asymmetry is deliberate, not an
    oversight -- it is the one place where the two objectives are allowed to
    disagree about the same pixels.
    """

    if not isinstance(map, VoxelMap):
        raise TypeError("map must be a VoxelMap")
    poses = _as_poses(camera_poses_world_optical)
    scores = np.zeros(poses.shape[0], dtype=np.float64)
    if poses.shape[0] == 0:
        return scores

    fx, fy, cx, cy = _intrinsics_from_fov(fov_deg, width, height)
    width, height = int(width), int(height)
    min_depth = float(min_depth_m)
    max_depth = float(max_depth_m)
    if not (0.0 < min_depth < max_depth):
        raise ValueError("require 0 < min_depth_m < max_depth_m")
    cos_max_inc = float(np.cos(np.radians(float(max_incidence_deg))))

    shell, hosts = unknown_shell(map)
    if shell.size == 0:
        return scores
    if shell.size > max_shell_cells:
        order = np.random.default_rng(int(seed)).permutation(shell.size)[: int(max_shell_cells)]
        order.sort()
        shell = shell[order]
        hosts = hosts[order]

    cells = map._centres(shell)
    res = float(map.res)
    near = float(map.spec.near)
    rng = np.random.default_rng(int(seed))

    for i, pose in enumerate(poses):
        R, eye = pose[:3, :3], pose[:3, 3]
        pc = (cells - eye) @ R
        z = pc[:, 2]
        safe_z = np.where(z > 0.0, z, 1.0)
        u = fx * pc[:, 0] / safe_z + cx
        v = fy * pc[:, 1] / safe_z + cy
        vis = (
            (z > near)
            & (z >= min_depth)
            & (z <= max_depth)
            & (u >= 0.0)
            & (u < width)
            & (v >= 0.0)
            & (v < height)
        )
        sel = np.flatnonzero(vis)
        if sel.size == 0:
            continue

        dvec = eye[None, :] - cells[sel]
        dist = np.linalg.norm(dvec, axis=1)
        dvec = dvec / np.maximum(dist[:, None], 1e-12)
        normals = map.surface_normals(map._centres(hosts[sel]))
        # The host's normal describes the face the host was observed on.  A shell
        # voxel offset *along* that normal is a guess about the same face; a
        # laterally adjacent one is a rim voxel whose exposed face points
        # sideways, and the host's normal says nothing about it -- judging it by
        # that normal rejected every rim at grazing incidence.  The offset
        # direction is the better normal estimate there.
        offsets = cells[sel] - map._centres(hosts[sel])
        offset_len = np.linalg.norm(offsets, axis=1)
        lateral = np.abs(np.einsum("ij,ij->i", offsets, normals)) < 0.5 * res
        lateral &= offset_len > 0.0
        effective = np.where(
            lateral[:, None],
            offsets / np.maximum(offset_len[:, None], 1e-12),
            normals,
        )
        cos_inc = np.einsum("ij,ij->i", effective, dvec)
        # A shell voxel whose host surface has no normal evidence (isolated or
        # coplanar-with-nothing) has no evidence against being seen: keep it and
        # let the occlusion test decide.  Rejecting on a zero normal would make
        # discovery collapse to whatever the normal estimator happens to like.
        undefined = (
            ~np.isfinite(normals).all(axis=1) | (np.linalg.norm(normals, axis=1) < 0.5)
        ) & ~lateral
        keep = (cos_inc >= cos_max_inc) | undefined
        sel = sel[keep]
        if sel.size == 0:
            continue

        if max_cells is not None and sel.size > int(max_cells):
            chosen = rng.choice(sel.size, size=int(max_cells), replace=False)
            chosen.sort()
            sel = sel[chosen]
        if sel.size == 0:
            continue

        target_flat = shell[sel]
        delta = cells[sel] - eye
        dist = np.linalg.norm(delta, axis=1)
        nd = delta / np.maximum(dist[:, None], 1e-12)
        # Half-voxel sampling, stopping half a voxel short of the shell voxel's
        # centre: a one-voxel-thick occluder (the usual case in a 2 cm map) can
        # no longer fall between two samples, and the target's own cell is never
        # sampled.  The old ``dist - 1.5 * res`` endpoint skipped the last one and
        # a half voxels of every ray, so a shell voxel behind a one-voxel wall
        # was scored as visible.
        nsteps = np.clip(
            np.floor((dist - 0.5 * res) / (0.5 * res)).astype(np.int64),
            0,
            _MAX_RAY_STEPS,
        )
        max_steps = int(nsteps.max()) if nsteps.size else 0
        good = np.ones(sel.size, dtype=bool)
        if max_steps > 0:
            step_t = (np.arange(max_steps, dtype=np.float64) + 0.5) * (0.5 * res)
            chunk = max(1, int(2_000_000 // max_steps))
            for start in range(0, sel.size, chunk):
                sl = slice(start, min(start + chunk, sel.size))
                pos = eye + nd[sl, None, :] * step_t[None, :, None]
                flat, ok = map._flat(pos)
                ok &= np.arange(max_steps)[None, :] < nsteps[sl, None]
                occupied = np.zeros(flat.shape, dtype=bool)
                occupied[ok] = map.state[flat[ok]] == SURFACE
                occupied &= flat != target_flat[sl, None]
                good[sl] = ~occupied.any(axis=1)

        scores[i] = float(np.count_nonzero(good))

    return scores
