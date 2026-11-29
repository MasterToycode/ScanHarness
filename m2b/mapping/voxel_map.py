"""Pure-NumPy voxel map for the M2-B scan."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

UNKNOWN, FREE, SURFACE = 0, 1, 2
STATE_NAMES = {UNKNOWN: "unknown", FREE: "free", SURFACE: "surface"}

# Fallback workspace box ``[lo, hi]`` when the caller does not supply bounds.
# It is *not* ground truth: only a convenient work volume for the aircraft stage.
DEFAULT_BOUNDS = ((-2.5, -5.5, 0.0), (2.5, 5.5, 3.0))

_EPS = 1e-12
_POP16 = np.array([bin(i).count("1") for i in range(1 << 16)], dtype=np.uint8)
_NEI26 = np.array(
    [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)
     if (i, j, k) != (0, 0, 0)],
    dtype=np.int64,
)


def _dir26() -> np.ndarray:
    """26 unit directions, ordered by ``(i, j, k)`` lexicographically."""
    v = _NEI26.astype(np.float64)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


DIR26 = _dir26()
DIR26.setflags(write=False)


def _popcount(bits) -> np.ndarray:
    """Number of set bits in each ``uint32`` mask."""
    b = np.asarray(bits, dtype=np.uint32)
    return (_POP16[b & np.uint32(0xFFFF)].astype(np.uint16)
            + _POP16[(b >> np.uint32(16)) & np.uint32(0xFFFF)].astype(np.uint16))


@dataclass(frozen=True)
class MapSpec:
    """Voxel-map geometry and observation rules.

    ``res`` is the voxel edge in metres.  ``min_dirs`` and ``min_angle_deg``
    define a "done" surface voxel: it needs at least ``min_dirs`` observation
    directions whose pairwise angle is greater than ``min_angle_deg``.
    """

    res: float = 0.04
    min_dirs: int = 2
    min_angle_deg: float = 35.0
    pad: float = 0.5
    near: float = 0.05
    free_stride: int = 4
    n_free_samples: int = 10
    depth_min_m: float = 0.05
    depth_max_m: float = 20.0

    def __post_init__(self) -> None:
        if not np.isfinite(self.res) or float(self.res) <= 0.0:
            raise ValueError("res must be finite and > 0")
        if int(self.min_dirs) < 1:
            raise ValueError("min_dirs must be >= 1")
        if not (0.0 <= float(self.min_angle_deg) <= 180.0):
            raise ValueError("min_angle_deg must lie in [0, 180]")
        if not np.isfinite(self.pad) or float(self.pad) < 0.0:
            raise ValueError("pad must be finite and >= 0")
        if not np.isfinite(self.near) or float(self.near) <= 0.0:
            raise ValueError("near must be finite and > 0")
        if int(self.free_stride) < 1:
            raise ValueError("free_stride must be >= 1")
        if int(self.n_free_samples) < 1:
            raise ValueError("n_free_samples must be >= 1")
        if not np.isfinite(self.depth_min_m) or float(self.depth_min_m) <= 0.0:
            raise ValueError("depth_min_m must be finite and > 0")
        if not np.isfinite(self.depth_max_m) or float(self.depth_max_m) <= float(self.depth_min_m):
            raise ValueError("depth_max_m must be finite and > depth_min_m")


class VoxelMap:
    """Three-state voxel map built only from depth images, poses and ``K``.

    Coordinate conventions
    ----------------------
    * ``depth_m[v, u]`` is metres and means
      ``distance_to_image_plane`` (the optical-axis ``Z``), not ray length.
    * ``T_world_from_camera_optical`` is a ``4x4`` matrix
      ``[[R, t], [0, 1]]`` with ``p_world = R @ p_camera + t``.  The camera
      optical frame is ``+X right, +Y down, +Z forward`` (OpenCV convention).
    * ``K`` is the standard 3x3 pinhole matrix; pixel centres are integer
      coordinates with ``u`` growing right and ``v`` growing down.  A valid
      pixel unprojects as ``X = (u - cx) * Z / fx`` and
      ``Y = (v - cy) * Z / fy``.

    States
    ------
    ``UNKNOWN`` has never been observed.  ``FREE`` was crossed by a depth ray
    before its first return.  ``SURFACE`` contains a valid depth return.
    A *frontier* voxel is ``SURFACE`` with fewer than the required observation
    directions; a region with no depth return is never promoted to surface.
    """

    def __init__(self, spec: MapSpec | None = None, bounds=None):
        self.spec = spec if spec is not None else MapSpec()
        if not isinstance(self.spec, MapSpec):
            raise TypeError("spec must be a MapSpec")
        self.res = float(self.spec.res)
        self._inv_res = 1.0 / self.res

        b = np.asarray(DEFAULT_BOUNDS if bounds is None else bounds, dtype=np.float64)
        if b.shape == (3, 2):                 # also accept per-axis (lo, hi)
            b = b.T
        if b.shape != (2, 3):
            raise ValueError("bounds must be [lo, hi] with shape (2,3), or (3,2)")
        if not np.all(np.isfinite(b)):
            raise ValueError("bounds must be finite")
        pad = float(self.spec.pad)
        self.lo = b[0] - pad
        hi = b[1] + pad
        if np.any(hi <= self.lo):
            raise ValueError("bounds hi must be greater than lo on every axis")
        self.dims = np.maximum(np.ceil((hi - self.lo) * self._inv_res).astype(np.int64), 1)
        self.hi = self.lo + self.dims * self.res
        self._dims = self.dims.astype(np.int64)
        self._dz = int(self._dims[2])
        self._dny = int(self._dims[1]) * int(self._dims[2])
        self.n = int(self.dims[0] * self.dims[1] * self.dims[2])
        if self.n >= 2 ** 31:
            raise ValueError("too many voxels for int32-sized flat indexing; increase res")

        self.state = np.zeros(self.n, dtype=np.uint8)
        self.dirs = np.zeros(self.n, dtype=np.uint32)
        self.done = np.zeros(self.n, dtype=np.uint8)

        self.n_surface = 0
        self.n_done = 0
        self.n_free = 0
        self.n_frames = 0

        self.DIR = DIR26
        ang = np.degrees(np.arccos(np.clip(self.DIR @ self.DIR.T, -1.0, 1.0)))
        compat = (ang > float(self.spec.min_angle_deg)) & ~np.eye(26, dtype=bool)
        self._compat = compat
        self._compat_bits = np.zeros(26, dtype=np.uint32)
        for d in range(26):
            self._compat_bits[d] = np.uint32(
                sum(1 << j for j in np.flatnonzero(compat[d]))
            )
        # For min_angle < 45 deg every pair of distinct 26-neighbours qualifies.
        self._compat_all = bool(compat[~np.eye(26, dtype=bool)].all())

    # ---------------------------------------------------------------- indexing
    def _flat_q(self, q):
        """Continuous voxel coordinates -> (flat index, inside-bounds mask)."""
        qf = np.floor(np.asarray(q, dtype=np.float64))
        ok = np.all((qf >= 0.0) & (qf < self._dims), axis=-1)
        ijk = np.clip(qf, 0.0, self._dims - 1).astype(np.int64)
        flat = ijk[..., 0] * self._dny + ijk[..., 1] * self._dz + ijk[..., 2]
        return flat, ok

    def _flat(self, points):
        """World points ``(..., 3)`` -> (flat index, inside-bounds mask)."""
        pts = np.asarray(points, dtype=np.float64)
        if pts.shape[-1:] != (3,):
            raise ValueError("points must have a trailing dimension of 3")
        return self._flat_q((pts - self.lo) * self._inv_res)

    def _ijk(self, flat) -> np.ndarray:
        flat = np.asarray(flat, dtype=np.int64)
        iz = flat % self._dz
        rem = flat // self._dz
        return np.stack((rem // self._dims[1], rem % self._dims[1], iz), axis=-1)

    def _centres(self, flat) -> np.ndarray:
        flat = np.asarray(flat, dtype=np.int64)
        return self.lo + (self._ijk(flat) + 0.5) * self.res

    # ---------------------------------------------------------------- masks
    def _done_from_masks(self, masks) -> np.ndarray:
        """Whether masks contain ``min_dirs`` pairwise-separated directions."""
        masks = np.asarray(masks, dtype=np.uint32)
        need = int(self.spec.min_dirs)
        if need <= 1:
            return masks != np.uint32(0)
        if self._compat_all:
            return _popcount(masks) >= need
        done = np.zeros(masks.shape[0], dtype=bool)
        cand = np.flatnonzero(_popcount(masks) >= need)
        if cand.size == 0:
            return done
        sub = masks[cand]
        acc = np.zeros(sub.shape[0], dtype=bool)
        for d in range(26):
            has = ((sub >> np.uint32(d)) & np.uint32(1)).astype(bool)
            if not has.any():
                continue
            cnt = _popcount(sub & self._compat_bits[d])
            acc |= has & (cnt >= need - 1)
        done[cand] = acc
        return done

    def _frontier_flat(self) -> np.ndarray:
        return np.flatnonzero((self.state == SURFACE) & (self.done == 0))

    def _recount(self) -> None:
        self.n_surface = int(np.count_nonzero(self.state == SURFACE))
        self.n_free = int(np.count_nonzero(self.state == FREE))
        self.n_done = int(np.count_nonzero((self.done != 0) & (self.state == SURFACE)))

    # ---------------------------------------------------------------- update
    def update(self, depth_m, T_world_from_camera_optical, K) -> dict:
        """Merge one depth frame into the map and return per-frame deltas.

        Parameters
        ----------
        depth_m:
            ``(H, W)`` metres, ``distance_to_image_plane``.  Non-finite,
            non-positive and out-of-window pixels are ignored.
        T_world_from_camera_optical:
            ``4x4`` optical -> world transform.
        K:
            ``3x3`` pinhole intrinsics for this depth image.
        """
        d_img = np.asarray(depth_m, dtype=np.float64)
        if d_img.ndim != 2:
            raise ValueError("depth_m must have shape (H, W)")
        M = np.asarray(T_world_from_camera_optical, dtype=np.float64)
        if M.shape != (4, 4):
            raise ValueError("T_world_from_camera_optical must be 4x4")
        if not np.all(np.isfinite(M)):
            raise ValueError("T_world_from_camera_optical contains non-finite values")
        Km = np.asarray(K, dtype=np.float64)
        if Km.shape != (3, 3):
            raise ValueError("K must be 3x3")
        if not np.all(np.isfinite(Km)):
            raise ValueError("K contains non-finite values")
        R, eye = M[:3, :3], M[:3, 3]
        fx, fy, cx, cy = Km[0, 0], Km[1, 1], Km[0, 2], Km[1, 2]
        if fx <= 0.0 or fy <= 0.0:
            raise ValueError("K fx and fy must be positive")

        self.n_frames += 1
        valid = (
            np.isfinite(d_img)
            & (d_img > 0.0)
            & (d_img >= float(self.spec.depth_min_m))
            & (d_img <= float(self.spec.depth_max_m))
        )
        n_rays = int(np.count_nonzero(valid))
        out = {
            "frame": self.n_frames,
            "n_rays": n_rays,
            "n_invalid_depth": int(d_img.size - n_rays),
            "n_surface_new": 0,
            "n_free_writes": 0,
            "n_free_new": 0,
            "n_done_new": 0,
        }
        if n_rays == 0:
            self._recount()
            out.update(self._totals())
            return out

        # ---- surface voxels from valid depth returns -----------------------
        v, u = np.nonzero(valid)
        z = d_img[v, u]
        ray = np.stack(
            [(u - cx) / fx, (v - cy) / fy, np.ones_like(z)], axis=-1
        )
        p_world = (ray * z[:, None]) @ R.T + eye
        flat_s, ok_s = self._flat(p_world)
        uniq = np.unique(flat_s[ok_s])
        if uniq.size:
            was_surface = self.state[uniq] == SURFACE
            n_surface_new = int(np.count_nonzero(~was_surface))
            if n_surface_new:
                self.state[uniq[~was_surface]] = SURFACE
                out["n_surface_new"] = n_surface_new

            # Direction = voxel centre -> optical centre, quantised to 26 bins.
            dv = eye[None, :] - self._centres(uniq)
            dv /= np.maximum(np.linalg.norm(dv, axis=1, keepdims=True), _EPS)
            di = np.argmax(dv @ self.DIR.T, axis=1)
            bits = np.left_shift(np.uint32(1), di.astype(np.uint32))
            old_bits = self.dirs[uniq]
            new_bits = old_bits | bits
            changed = new_bits != old_bits
            self.dirs[uniq] = new_bits
            if changed.any():
                idx = uniq[changed]
                newly_done = self._done_from_masks(self.dirs[idx]) & (self.done[idx] == 0)
                if newly_done.any():
                    self.done[idx[newly_done]] = 1
                    out["n_done_new"] = int(np.count_nonzero(newly_done))

        # ---- free space along rays ---------------------------------------
        # Sample every ``free_stride``-th pixel.  The far endpoint is the
        # Euclidean distance to the measured point (z * ||ray||), not z.
        ss = max(1, int(self.spec.free_stride))
        if ss == 1:
            fv, fu = np.nonzero(valid)
        else:
            fv_sub, fu_sub = np.nonzero(valid[::ss, ::ss])
            fv, fu = fv_sub * ss, fu_sub * ss
        if fv.size:
            zf = d_img[fv, fu]
            ray_f = np.stack(
                [(fu - cx) / fx, (fv - cy) / fy, np.ones_like(zf)], axis=-1
            )
            ray_len = np.linalg.norm(ray_f, axis=1)
            range_m = zf * ray_len
            dir_world = (ray_f / np.maximum(ray_len[:, None], _EPS)) @ R.T
            keep = range_m > float(self.spec.near) + _EPS
            if keep.any():
                range_k = range_m[keep]
                near = float(self.spec.near)
                n_free = int(self.spec.n_free_samples)
                frac = (np.arange(n_free, dtype=np.float64) + 0.5) / n_free
                tt = near + (range_k - near)[:, None] * frac[None, :]
                pos = eye + dir_world[keep][:, None, :] * tt[:, :, None]
                flat_f, ok_f = self._flat(pos)
                idx_f = flat_f[ok_f]
                if idx_f.size:
                    unk = self.state[idx_f] == UNKNOWN
                    n_unknown = int(np.count_nonzero(unk))
                    if n_unknown:
                        self.state[idx_f[unk]] = FREE
                    out["n_free_new"] = n_unknown
                    out["n_free_writes"] = int(idx_f.size)

        self._recount()
        out.update(self._totals())
        return out

    def _totals(self) -> dict:
        return {
            "n_surface": self.n_surface,
            "n_done": self.n_done,
            "n_free": self.n_free,
            "n_frontier": self.n_surface - self.n_done,
            "est_coverage": self.estimated_coverage(),
        }

    # ---------------------------------------------------------------- queries
    def estimated_coverage(self) -> float:
        """Done surface voxels / discovered surface voxels, in ``[0, 1]``."""
        if self.n_surface <= 0:
            return 0.0
        return float(self.n_done) / float(self.n_surface)

    def frontier_cells(self) -> np.ndarray:
        """``(N, 3)`` world centres of discovered but not-yet-done surface voxels."""
        return self._centres(self._frontier_flat())

    def surface_points(self) -> np.ndarray:
        """``(N, 3)`` world centres of all discovered surface voxels."""
        return self._centres(np.flatnonzero(self.state == SURFACE))

    def surface_normals(self, cells=None) -> np.ndarray:
        """Outward unit normals for surface voxels near ``cells``.

        The plane direction comes from the local 26-neighbour surface
        covariance; its sign is chosen from the recorded observation
        directions (voxel -> camera), falling back to neighbouring ``FREE``
        voxels when no direction is recorded.  This uses only map data.
        """
        if cells is None:
            flat = np.flatnonzero(self.state == SURFACE)
        else:
            pts = np.asarray(cells, dtype=np.float64)
            if pts.size == 0:
                return np.empty((0, 3), dtype=np.float64)
            if pts.ndim != 2 or pts.shape[1] != 3:
                raise ValueError("cells must have shape (N, 3)")
            flat, ok = self._flat(pts)
            if not ok.all():
                raise ValueError("cells contain points outside the map bounds")
        return self._normals_from_flat(flat)

    def _normals_from_flat(self, flat) -> np.ndarray:
        flat = np.asarray(flat, dtype=np.int64)
        n = int(flat.size)
        if n == 0:
            return np.empty((0, 3), dtype=np.float64)

        ijk = self._ijk(flat)
        rel = np.zeros((n, 26, 3), dtype=np.float64)
        hits = np.zeros((n, 26), dtype=bool)
        for j, off in enumerate(_NEI26):
            q = ijk + off
            inside = np.all((q >= 0) & (q < self._dims), axis=1)
            qc = np.clip(q, 0, self._dims - 1)
            f = qc[:, 0] * self._dny + qc[:, 1] * self._dz + qc[:, 2]
            hit = inside & (self.state[f] == SURFACE)
            hits[:, j] = hit
            rel[:, j, :] = np.where(hit[:, None], off.astype(np.float64) * self.res, 0.0)

        cov = np.einsum("nki,nkj->nij", rel, rel)
        eigval, eigvec = np.linalg.eigh(cov)
        normals = eigvec[:, :, 0].copy()
        lengths = np.linalg.norm(normals, axis=1)
        good = lengths > _EPS
        normals[good] /= lengths[good, None]
        degenerate = ~good
        if n:
            scale = np.maximum(eigval[:, 2], _EPS)
            degenerate |= eigval[:, 1] <= 1e-9 * scale

        # Orientation hint: mean recorded observation direction (voxel->camera).
        hint = np.zeros((n, 3), dtype=np.float64)
        bits = self.dirs[flat]
        for d in range(26):
            has = ((bits >> np.uint32(d)) & np.uint32(1)).astype(bool)
            if has.any():
                hint[has] += self.DIR[d]

        # Fallback hint: direction towards neighbouring FREE voxels.
        hint_norm = np.linalg.norm(hint, axis=1)
        need_free = hint_norm <= _EPS
        if need_free.any():
            free_hint = np.zeros((n, 3), dtype=np.float64)
            for axis in range(3):
                for sign in (1, -1):
                    q = ijk.copy()
                    q[:, axis] += sign
                    inside = np.all((q >= 0) & (q < self._dims), axis=1)
                    qc = np.clip(q, 0, self._dims - 1)
                    f = qc[:, 0] * self._dny + qc[:, 1] * self._dz + qc[:, 2]
                    free = inside & (self.state[f] == FREE)
                    free_hint[free, axis] += sign
            hint[need_free] = free_hint[need_free]
            hint_norm = np.linalg.norm(hint, axis=1)

        # Low-neighbour / degenerate PCA: use the orientation hint itself.
        use_hint = degenerate & (hint_norm > _EPS)
        if use_hint.any():
            normals[use_hint] = hint[use_hint] / hint_norm[use_hint, None]
        use_z = degenerate & ~use_hint
        if use_z.any():
            normals[use_z] = np.array([0.0, 0.0, 1.0])
            hint[use_z] = 0.0

        dot = np.einsum("ij,ij->i", normals, hint)
        flip = dot < 0.0
        normals[flip] *= -1.0
        return normals

    def summary(self) -> dict:
        surf = np.flatnonzero(self.state == SURFACE)
        n_unknown = int(self.n - self.n_surface - self.n_free)
        return {
            "res": self.res,
            "min_dirs": int(self.spec.min_dirs),
            "min_angle_deg": float(self.spec.min_angle_deg),
            "depth_min_m": float(self.spec.depth_min_m),
            "depth_max_m": float(self.spec.depth_max_m),
            "near": float(self.spec.near),
            "free_stride": int(self.spec.free_stride),
            "n_voxels": self.n,
            "dims": [int(x) for x in self.dims],
            "bounds": [[float(x) for x in self.lo], [float(x) for x in self.hi]],
            "n_frames": self.n_frames,
            "n_surface": self.n_surface,
            "n_done": self.n_done,
            "n_frontier": self.n_surface - self.n_done,
            "n_free": self.n_free,
            "n_unknown": n_unknown,
            "est_coverage": self.estimated_coverage(),
            "mean_dirs_per_surface": (
                float(_popcount(self.dirs[surf]).mean()) if surf.size else 0.0
            ),
            "dir_obs_total": int(_popcount(self.dirs[surf]).sum()) if surf.size else 0,
            "compat_all_pairs": bool(self._compat_all),
        }
