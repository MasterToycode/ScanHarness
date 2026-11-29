"""World-aligned voxel grids for the M4-2.2C multi-resolution map.

The indexing rules are byte-compatible with :class:`m2b.mapping.VoxelMap`:

* ``lo`` is the world position of the grid's lower corner;
* a world point ``p`` falls in cell ``floor((p - lo) / res)``;
* the flat index is ``ix * dims[1] * dims[2] + iy * dims[2] + iz``;
* a cell centre is ``lo + (ijk + 0.5) * res``.

Only NumPy is used.  A grid is immutable; changing the extent means creating a
new :class:`WorldGrid` (the allocator's region keys depend on that stability).
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping

import numpy as np

_EPS = 1e-12

#: Number of voxels must fit ``int32`` flat indexing, as in ``VoxelMap``.
_MAX_CELLS = 2 ** 31


def _as_vector(values: Any, *, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if array.shape != (3,):
        raise ValueError(f"{name} must be a length-3 vector")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    return array


class WorldGrid:
    """A dense, world-aligned voxel grid (no occupancy state of its own)."""

    def __init__(self, lo: Iterable[float], res: float, dims: Iterable[int]) -> None:
        lo_array = _as_vector(lo, name="lo")
        res_value = float(res)
        if not math.isfinite(res_value) or res_value <= 0.0:
            raise ValueError(f"res must be finite and > 0, got {res!r}")
        dims_array = np.asarray(dims, dtype=np.int64).reshape(-1)
        if dims_array.shape != (3,):
            raise ValueError("dims must be a length-3 vector")
        if np.any(dims_array <= 0):
            raise ValueError("dims must be positive on every axis")
        n = int(dims_array[0] * dims_array[1] * dims_array[2])
        if n >= _MAX_CELLS:
            raise ValueError(
                "too many voxels for int32-sized flat indexing; increase res"
            )

        dims_array.setflags(write=False)
        lo_array.setflags(write=False)
        self._lo = lo_array
        self._res = res_value
        self._dims = dims_array
        self._n = n
        self._dz = int(dims_array[2])
        self._dny = int(dims_array[1]) * self._dz
        hi = lo_array + dims_array.astype(np.float64) * res_value
        hi.setflags(write=False)
        self._hi = hi

    # ----------------------------------------------------------- constructors
    @classmethod
    def from_bounds(
        cls, lo: Iterable[float], hi: Iterable[float], res: float
    ) -> "WorldGrid":
        """Cover ``[lo, hi]`` with whole cells of edge ``res`` (no padding)."""
        lo_array = _as_vector(lo, name="lo")
        hi_array = _as_vector(hi, name="hi")
        if np.any(hi_array <= lo_array):
            raise ValueError("bounds hi must be greater than lo on every axis")
        res_value = float(res)
        if not math.isfinite(res_value) or res_value <= 0.0:
            raise ValueError(f"res must be finite and > 0, got {res!r}")
        dims = np.maximum(
            np.ceil((hi_array - lo_array) / res_value).astype(np.int64), 1
        )
        return cls(lo_array, res_value, dims)

    @staticmethod
    def expand_bounds(
        lo: Iterable[float], hi: Iterable[float], margin_m: float = 0.0
    ) -> tuple[np.ndarray, np.ndarray]:
        """Grow ``[lo, hi]`` by ``margin_m`` on every side (lowered corner/hi).

        Returns fresh ``float64`` arrays; callers use this before
        :meth:`from_bounds` when the observation volume is expected to exceed
        the current map.  The margin is axis-uniform and must be finite and
        non-negative.
        """
        lo_array = _as_vector(lo, name="lo")
        hi_array = _as_vector(hi, name="hi")
        if np.any(hi_array <= lo_array):
            raise ValueError("bounds hi must be greater than lo on every axis")
        margin = float(margin_m)
        if not math.isfinite(margin) or margin < 0.0:
            raise ValueError(f"margin_m must be finite and >= 0, got {margin_m!r}")
        return lo_array - margin, hi_array + margin

    # --------------------------------------------------------------- metadata
    @property
    def lo(self) -> np.ndarray:
        """Lower corner in world metres (read-only)."""
        return self._lo

    @property
    def hi(self) -> np.ndarray:
        """Upper corner after whole-cell rounding (read-only)."""
        return self._hi

    @property
    def res(self) -> float:
        return self._res

    @property
    def dims(self) -> np.ndarray:
        """``(3,)`` int64 cell counts per axis (read-only)."""
        return self._dims

    @property
    def n(self) -> int:
        return self._n

    def __len__(self) -> int:
        return self._n

    def __repr__(self) -> str:
        dims = tuple(int(value) for value in self._dims)
        lo = tuple(float(value) for value in self._lo)
        return f"WorldGrid(res={self._res:g}, dims={dims}, lo={lo})"

    # --------------------------------------------------------------- indexing
    def index_of(self, points) -> tuple[np.ndarray, np.ndarray]:
        """World points ``(..., 3)`` -> ``(ijk, ok)``.

        ``ijk`` is clipped into the grid so it is always safe to use as an
        index; ``ok`` is ``False`` for points outside the grid or with a
        non-finite coordinate.  Output keeps the leading shape of ``points``.
        """
        array = np.asarray(points, dtype=np.float64)
        if array.shape[-1:] != (3,):
            raise ValueError("points must have a trailing dimension of 3")
        finite = np.all(np.isfinite(array), axis=-1)
        safe = np.where(finite[..., None], array, self._lo)
        q = np.floor((safe - self._lo) / self._res)
        inside = finite & np.all((q >= 0.0) & (q < self._dims.astype(np.float64)), axis=-1)
        ijk = np.clip(q, 0.0, (self._dims - 1).astype(np.float64)).astype(np.int64)
        return ijk, inside

    def _checked_ijk(self, ijk) -> np.ndarray:
        array = np.asarray(ijk)
        if array.shape[-1:] != (3,):
            raise ValueError("ijk must have a trailing dimension of 3")
        if not np.issubdtype(array.dtype, np.integer):
            numeric = np.asarray(array, dtype=np.float64)
            if not np.all(np.isfinite(numeric)) or not np.array_equal(
                numeric, np.round(numeric)
            ):
                raise ValueError("ijk must contain integer values")
            array = numeric.astype(np.int64)
        array = np.asarray(array, dtype=np.int64)
        if np.any(array < 0) or np.any(array >= self._dims):
            raise ValueError("ijk outside the grid")
        return array

    def flat(self, ijk) -> np.ndarray:
        """Integer cell coordinates ``(..., 3)`` -> flat indices ``int64``."""
        array = self._checked_ijk(ijk)
        return array[..., 0] * self._dny + array[..., 1] * self._dz + array[..., 2]

    def flat_of_points(self, points) -> tuple[np.ndarray, np.ndarray]:
        """World points -> ``(flat, ok)``; ``flat`` is clipped when ``ok=False``."""
        ijk, ok = self.index_of(points)
        return self.flat(ijk), ok

    def ijk_of_flat(self, flat) -> np.ndarray:
        """Flat indices -> cell coordinates ``(..., 3)`` ``int64``."""
        array = np.asarray(flat, dtype=np.int64)
        if np.any(array < 0) or np.any(array >= self._n):
            raise ValueError("flat index outside the grid")
        iz = array % self._dz
        remainder = array // self._dz
        iy = remainder % int(self._dims[1])
        ix = remainder // int(self._dims[1])
        return np.stack((ix, iy, iz), axis=-1).astype(np.int64)

    def centres(self, ijk) -> np.ndarray:
        """Cell coordinates ``(..., 3)`` -> world centres ``float64``."""
        array = self._checked_ijk(ijk).astype(np.float64)
        return self._lo + (array + 0.5) * self._res

    # ---------------------------------------------------------- serialisation
    def as_dict(self) -> dict[str, Any]:
        """JSON-safe fingerprint; restoring it reproduces the same grid."""
        return {
            "lo": [float(value) for value in self._lo],
            "hi": [float(value) for value in self._hi],
            "res": float(self._res),
            "dims": [int(value) for value in self._dims],
            "n": int(self._n),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "WorldGrid":
        """Rebuild a grid from :meth:`as_dict` (validates the fingerprint)."""
        if not isinstance(payload, Mapping):
            raise TypeError("grid payload must be a mapping")
        try:
            lo = payload["lo"]
            dims = payload["dims"]
            res = float(payload["res"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("grid payload is missing lo/res/dims") from exc
        grid = cls(lo, res, dims)
        if "n" in payload and int(payload["n"]) != grid.n:
            raise ValueError("grid payload n does not match dims")
        return grid


__all__ = ["WorldGrid"]
