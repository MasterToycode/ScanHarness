"""World-aligned surface patch index for the M3-2 evidence layer.

Why a grid and not connected components
---------------------------------------
Evidence has to be comparable across ``map_version`` values: a patch that was
"under-sampled at version 7" must still be the same patch at version 12, or the
quality history is meaningless.  A world-aligned cell grid gives that for free
(the cell is derived from the voxel's world centre only), while a connectivity
segmentation would renumber every patch whenever the map grows.  The grid is
also generic: it makes no assumption about the aircraft's 48 fuselage regions
(:mod:`agent_harness.regions`) and works for any scanned object.

Definition
----------
For patch size ``s`` (metres), the cell of a voxel is::

    cell = (floor((c.x - lo.x) / s), floor((c.y - lo.y) / s), floor((c.z - lo.z) / s))

where ``c`` is the voxel *centre* (``lo + (ijk + 0.5) * res``, identical to
``VoxelMap._centres``) and ``lo`` is the map's lower corner (``target_map.lo``).
The computation is done in voxel units -- ``floor((ijk + 0.5) * res / s)`` -- so
it is mathematically the same expression without subtracting two world
coordinates (no cancellation for objects far from the origin).  A voxel centre
that falls exactly on a cell plane belongs to the upper cell, as ``floor`` says.

The patch id is ``p_<ix>_<iy>_<iz>`` with signed decimal integers, e.g.
``p_-3_2_0`` or ``p_17_-1_41``.  That string is filesystem-safe (letters,
digits, ``_`` and a leading minus inside a component; no ``/``, ``.`` or
backslash), stable for a given grid and patch size, and sorts lexicographically
-- which means :attr:`SurfacePatchIndex.patch_ids` ordering is deterministic.

Invariants
----------
* **Ids never change.**  Once a cell exists, its id is fixed.  New surface
  voxels either join an existing patch or create a new one; nothing is renamed.
  Consequently the grid (``res`` / ``lo`` / ``dims`` / ``n``) is part of the
  contract: :meth:`SurfacePatchIndex.update` refuses a map whose grid differs
  from the one the index was built on.
* **Membership is monotone.**  A voxel is added the first time it is seen as
  ``SURFACE`` and is never removed, even if a caller rewrites ``state`` by hand.
  ``VoxelMap`` itself never demotes a surface voxel, so in normal operation
  (indexed voxels) == (currently ``SURFACE`` voxels); :mod:`completeness`
  re-filters against the live state anyway so a hand-edited map cannot inflate
  a metric.
* **Incremental.**  A ``seen`` mask makes :meth:`SurfacePatchIndex.update` cost
  ``O(n_surface_new + n)``, not ``O(n_patches * n)``.  Existing patches are
  found through a ``cell -> registry`` dict, and all per-voxel work is NumPy
  vectorised: no Python loop ever runs over the 2.7M map voxels.

Geometry per patch
------------------
``PatchRecord`` carries:

* ``centroid_world_m`` -- mean of the patch's voxel centres.
* ``voxel_count`` -- number of surface voxels in the patch.
* ``area_estimate_m2 = voxel_count * res**2`` -- a *voxel-count-based* estimate
  of the surface area the patch covers.  It is an upper-ish estimate (it counts
  the full face area of every occupied voxel, so a one-voxel-thick plane yields
  one voxel face per voxel rather than a meshed area) and it is deliberately
  cheap: no meshing, no normals integration, no GT/mesh access.
* ``normal_world`` -- the eigenvector of the smallest eigenvalue of the centred
  voxel-centre covariance (``np.linalg.eigh``), i.e. the local plane normal.  It
  is ``None`` for patches with fewer than three voxels (a plane is not defined
  by two points).  The sign is chosen to point *away* from the map centroid; if
  that dot product is zero (a single patch, or a symmetric arrangement) the
  first component with ``|value| > 1e-12`` is forced positive so the output stays
  deterministic.  For degenerate (line-like) patches the smallest eigenvector is
  geometrically ambiguous; it is still returned deterministically, but callers
  should not read it as a plane normal.

Performance: :meth:`SurfacePatchIndex.from_map` on 100k surface voxels runs in
tens of milliseconds (one ``floor`` on the surface subset, one ``np.unique``
over cells, one small Python loop over *distinct cells*).
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np

from m2b.mapping import SURFACE

from .contracts import DEFAULT_PATCH_SIZE_M, PATCH_SCHEMA_VERSION, PatchRecord

_EPS = 1e-12

#: Attributes every supported target map must expose (a ``VoxelMap`` satisfies
#: all of them).  Duck typing keeps this module free of an ``m2b`` import cycle
#: beyond the state constant.
_REQUIRED_MAP_ATTRS = ("state", "lo", "res", "n", "dims")

#: Prefix of a patch id; see the module docstring for the full format.
PATCH_ID_PREFIX = "p_"


def _patch_id_of_cell(cell: tuple[int, int, int]) -> str:
    """Filesystem-safe, stable id for a cell (``p_<ix>_<iy>_<iz>``)."""
    return f"{PATCH_ID_PREFIX}{int(cell[0])}_{int(cell[1])}_{int(cell[2])}"


class SurfacePatchIndex:
    """Stable world-aligned patch index over the ``SURFACE`` voxels of a map.

    Construct with :meth:`from_map` (bind + index), resume with
    :meth:`from_dict`, then call :meth:`update` once per accepted map version.
    An index created with ``SurfacePatchIndex(...)`` alone is unbound; the first
    :meth:`update` binds it to the map it receives.
    """

    def __init__(self, patch_size_m: float = DEFAULT_PATCH_SIZE_M) -> None:
        size = float(patch_size_m)
        if not math.isfinite(size) or size <= 0.0:
            raise ValueError(f"patch_size_m must be finite and > 0, got {patch_size_m!r}")
        self._patch_size = size
        self._bound = False
        self._n = 0
        self._res = 0.0
        self._dims = np.zeros(3, dtype=np.int64)
        self._lo = np.zeros(3, dtype=np.float64)
        self._flat_reg = np.zeros(0, dtype=np.int32)
        self._seen = np.zeros(0, dtype=bool)
        self._indexed = np.zeros(0, dtype=np.int64)
        self._reg_ids: list[str] = []
        self._cells: list[tuple[int, int, int]] = []
        self._cell_to_reg: dict[tuple[int, int, int], int] = {}
        self._id_to_reg: dict[str, int] = {}
        self._group_cache: dict[int, np.ndarray] | None = None
        self._record_cache: tuple[PatchRecord, ...] | None = None
        self._record_by_id: dict[str, PatchRecord] = {}
        self._ordinal_cache: np.ndarray | None = None
        self._ordinal_of: dict[str, int] | None = None

    # ------------------------------------------------------------ properties
    @property
    def patch_size_m(self) -> float:
        """Edge length of a patch cell in metres."""
        return float(self._patch_size)

    @property
    def patch_ids(self) -> tuple[str, ...]:
        """All patch ids in ascending (lexicographic, deterministic) order."""
        return tuple(sorted(self._reg_ids))

    @property
    def n_voxels(self) -> int:
        """Number of map voxels the index was bound to (0 while unbound)."""
        return int(self._n)

    @property
    def origin_world_m(self) -> tuple[float, float, float]:
        """Lower corner of the map grid the cells are measured from (``map.lo``).

        Kept public so sibling families can re-derive a cell from a world point
        without importing private state: ``cell = floor((p - origin) / patch_size_m)``.
        """
        return (float(self._lo[0]), float(self._lo[1]), float(self._lo[2]))

    @property
    def res_m(self) -> float:
        """Voxel edge of the bound map in metres (0 while unbound)."""
        return float(self._res)

    def __len__(self) -> int:
        return len(self._reg_ids)

    def __repr__(self) -> str:
        return (
            f"SurfacePatchIndex(patches={len(self._reg_ids)}, voxels={int(self._indexed.size)}, "
            f"patch_size_m={self._patch_size:g})"
        )

    # ---------------------------------------------------------------- binding
    @classmethod
    def from_map(cls, target_map, *, patch_size_m: float = DEFAULT_PATCH_SIZE_M) -> "SurfacePatchIndex":
        """Build an index over every ``SURFACE`` voxel currently in ``target_map``."""
        index = cls(patch_size_m)
        index._bind(target_map)
        index.update(target_map)
        return index

    def _bind(self, target_map) -> None:
        """Capture the grid of ``target_map`` and allocate the per-voxel arrays."""
        for name in _REQUIRED_MAP_ATTRS:
            if not hasattr(target_map, name):
                raise TypeError(f"target map is missing required attribute {name!r}")
        dims = np.asarray(target_map.dims, dtype=np.int64).reshape(-1)
        lo = np.asarray(target_map.lo, dtype=np.float64).reshape(-1)
        res = float(target_map.res)
        n = int(target_map.n)
        if dims.shape != (3,) or lo.shape != (3,):
            raise ValueError("target map dims/lo must be length-3 vectors")
        if int(dims[0] * dims[1] * dims[2]) != n or n <= 0:
            raise ValueError(f"target map dims {tuple(int(v) for v in dims)} do not multiply to n={n}")
        if not np.isfinite(res) or res <= 0.0:
            raise ValueError(f"target map res must be finite and > 0, got {res!r}")
        if not np.all(np.isfinite(lo)):
            raise ValueError("target map lo must be finite")
        self._bound = True
        self._n = n
        self._res = res
        self._dims = dims.astype(np.int64)
        self._lo = lo.astype(np.float64)
        self._flat_reg = np.full(n, -1, dtype=np.int32)
        self._seen = np.zeros(n, dtype=bool)
        self._indexed = np.zeros(0, dtype=np.int64)

    def _require_same_grid(self, target_map) -> None:
        """Refuse a map whose grid differs (ids would silently change)."""
        if int(target_map.n) != self._n:
            raise ValueError(
                f"target map n={int(target_map.n)} differs from the indexed grid n={self._n}; "
                "a grid change would renumber patches"
            )
        if not math.isclose(float(target_map.res), self._res, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(
                f"target map res={float(target_map.res)!r} differs from the indexed res={self._res!r}"
            )
        lo = np.asarray(target_map.lo, dtype=np.float64).reshape(-1)
        if lo.shape != (3,) or not np.allclose(lo, self._lo, rtol=0.0, atol=1e-9):
            raise ValueError("target map lo differs from the indexed grid origin; patch ids would change")
        dims = np.asarray(target_map.dims, dtype=np.int64).reshape(-1)
        if not np.array_equal(dims, self._dims):
            raise ValueError("target map dims differ from the indexed grid")

    # ---------------------------------------------------------------- indexing
    def _ijk(self, flat: np.ndarray) -> np.ndarray:
        """Flat voxel indices -> integer voxel coordinates (same order as map)."""
        flat = np.asarray(flat, dtype=np.int64)
        nz = int(self._dims[2])
        ny = int(self._dims[1])
        iz = flat % nz
        rem = flat // nz
        return np.stack((rem // ny, rem % ny, iz), axis=-1)

    def _centres(self, flat: np.ndarray) -> np.ndarray:
        """Flat voxel indices -> world voxel centres (float64)."""
        flat = np.asarray(flat, dtype=np.int64)
        if flat.size == 0:
            return np.zeros((0, 3), dtype=np.float64)
        return self._lo + (self._ijk(flat).astype(np.float64) + 0.5) * self._res

    def _cells_of_flat(self, flat: np.ndarray) -> np.ndarray:
        """Flat voxel indices -> ``(k, 3)`` int64 cell coordinates.

        Computed as ``floor((ijk + 0.5) * res / patch_size)`` -- the same value
        as ``floor((centre - lo) / patch_size)``, without subtracting world
        coordinates.
        """
        ijk = self._ijk(flat).astype(np.float64)
        return np.floor((ijk + 0.5) * (self._res / self._patch_size)).astype(np.int64)

    def update(self, target_map) -> tuple[str, ...]:
        """Add newly visible ``SURFACE`` voxels; return the touched patch ids.

        Only voxels that were not indexed before are processed, so repeated
        calls on an unchanged map return ``()`` and cost one boolean scan.
        """
        if not self._bound:
            self._bind(target_map)
        self._require_same_grid(target_map)
        state = np.asarray(target_map.state)
        if state.shape != (self._n,):
            raise ValueError(f"target map state must have shape ({self._n},), got {state.shape}")
        surface = state == SURFACE
        new_flat = np.flatnonzero(surface & ~self._seen)
        if new_flat.size == 0:
            return ()

        cells = self._cells_of_flat(new_flat)
        unique_cells, inverse = np.unique(cells, axis=0, return_inverse=True)
        inverse = np.asarray(inverse, dtype=np.int64).reshape(-1)
        reg_of_cell = np.empty(unique_cells.shape[0], dtype=np.int32)
        touched: list[str] = []
        for row in range(unique_cells.shape[0]):
            cell = (
                int(unique_cells[row, 0]),
                int(unique_cells[row, 1]),
                int(unique_cells[row, 2]),
            )
            reg = self._cell_to_reg.get(cell)
            if reg is None:
                patch_id = _patch_id_of_cell(cell)
                reg = len(self._reg_ids)
                self._reg_ids.append(patch_id)
                self._cells.append(cell)
                self._cell_to_reg[cell] = reg
                self._id_to_reg[patch_id] = reg
                self._ordinal_of = None
            reg_of_cell[row] = reg
            touched.append(self._reg_ids[reg])

        self._flat_reg[new_flat] = reg_of_cell[inverse]
        self._seen[new_flat] = True
        self._indexed = np.concatenate((self._indexed, new_flat))

        self._group_cache = None
        self._record_cache = None
        self._record_by_id = {}
        self._ordinal_cache = None
        return tuple(sorted(touched))

    # ------------------------------------------------------------- accessors
    def _ordinals(self) -> dict[str, int]:
        """Patch id -> position in the sorted :attr:`patch_ids` tuple."""
        if self._ordinal_of is None:
            self._ordinal_of = {patch_id: i for i, patch_id in enumerate(self.patch_ids)}
        return self._ordinal_of

    def ordinal(self, patch_id: str) -> int:
        """Position of ``patch_id`` in the sorted :attr:`patch_ids` tuple.

        Ordinals are positional: adding a patch whose id sorts before an
        existing one shifts the later ordinals.  Treat the result as valid until
        the next :meth:`update` call.
        """
        key = str(patch_id)
        try:
            return self._ordinals()[key]
        except KeyError:
            raise KeyError(key) from None

    def patch_id_of_flat(self, flat_index: int) -> str | None:
        """Patch id owning a flat voxel index, or ``None`` if not surface-indexed."""
        idx = int(flat_index)
        if idx < 0 or idx >= self._n:
            return None
        reg = int(self._flat_reg[idx])
        if reg < 0:
            return None
        return self._reg_ids[reg]

    def _grouped(self) -> dict[int, np.ndarray]:
        """Registry index -> sorted flat indices (cached until the next update)."""
        if self._group_cache is None:
            groups: dict[int, np.ndarray] = {}
            if self._indexed.size:
                flat = np.asarray(self._indexed, dtype=np.int64)
                reg = np.asarray(self._flat_reg[flat], dtype=np.int64)
                order = np.argsort(reg, kind="stable")
                flat_sorted = flat[order]
                reg_sorted = reg[order]
                counts = np.bincount(reg_sorted, minlength=len(self._reg_ids))
                start = 0
                for registry in range(len(self._reg_ids)):
                    stop = start + int(counts[registry])
                    if stop > start:
                        groups[registry] = flat_sorted[start:stop]
                    start = stop
            self._group_cache = groups
        return self._group_cache

    def flat_indices(self, patch_id: str) -> np.ndarray:
        """``int64`` flat voxel indices of a patch (copy; sorted ascending)."""
        registry = self._id_to_reg.get(str(patch_id))
        if registry is None:
            raise KeyError(str(patch_id))
        group = self._grouped().get(registry)
        if group is None:
            return np.zeros(0, dtype=np.int64)
        return np.array(group, dtype=np.int64, copy=True)

    def voxel_count(self, patch_id: str) -> int:
        """Number of surface voxels indexed into ``patch_id``."""
        registry = self._id_to_reg.get(str(patch_id))
        if registry is None:
            raise KeyError(str(patch_id))
        group = self._grouped().get(registry)
        return 0 if group is None else int(group.size)

    def voxel_patch_ordinals(self) -> np.ndarray:
        """``int32`` array of length ``target_map.n``: patch ordinal or ``-1``.

        The ordinal is the position in :attr:`patch_ids`.  The returned array is
        a read-only cached view; it is rebuilt (and therefore re-fetched) after
        an :meth:`update` that adds patches.
        """
        if self._ordinal_cache is None:
            ordinals = self._ordinals()
            lookup = np.empty(len(self._reg_ids), dtype=np.int32)
            for registry, patch_id in enumerate(self._reg_ids):
                lookup[registry] = ordinals[patch_id]
            array = np.full(self._n, -1, dtype=np.int32)
            indexed = self._flat_reg >= 0
            if array.size and bool(np.any(indexed)):
                array[indexed] = lookup[self._flat_reg[indexed]]
            array.setflags(write=False)
            self._ordinal_cache = array
        return self._ordinal_cache

    # --------------------------------------------------------------- geometry
    def records(self) -> tuple[PatchRecord, ...]:
        """Geometry of every patch, sorted by patch id (cached)."""
        if self._record_cache is None:
            self._build_records()
        assert self._record_cache is not None
        return self._record_cache

    def record(self, patch_id: str) -> PatchRecord | None:
        """Geometry of one patch, or ``None`` for an unknown id."""
        if self._record_cache is None:
            self._build_records()
        return self._record_by_id.get(str(patch_id))

    def _build_records(self) -> None:
        grouped = self._grouped()
        if self._indexed.size:
            map_centroid = self._centres(self._indexed).mean(axis=0)
        else:
            map_centroid = np.zeros(3, dtype=np.float64)
        records: list[PatchRecord] = []
        by_id: dict[str, PatchRecord] = {}
        for registry, patch_id in enumerate(self._reg_ids):
            group = grouped.get(registry)
            flat = np.zeros(0, dtype=np.int64) if group is None else group
            count = int(flat.size)
            if count:
                centres = self._centres(flat)
                centroid = centres.mean(axis=0)
                normal = _plane_normal(centres, centroid, map_centroid)
            else:
                cell = np.asarray(self._cells[registry], dtype=np.float64)
                centroid = self._lo + (cell + 0.5) * self._patch_size
                normal = None
            record = PatchRecord(
                patch_id=patch_id,
                cell=self._cells[registry],
                centroid_world_m=(float(centroid[0]), float(centroid[1]), float(centroid[2])),
                voxel_count=count,
                area_estimate_m2=float(count) * self._res * self._res,
                normal_world=normal,
            )
            records.append(record)
            by_id[patch_id] = record
        records.sort(key=lambda item: item.patch_id)
        self._record_cache = tuple(records)
        self._record_by_id = by_id

    # ---------------------------------------------------------- serialisation
    def as_dict(self) -> dict[str, Any]:
        """JSON-safe payload; compact integer lists (not a point cloud).

        ``seen`` is not stored: by construction the seen mask equals
        ``flat_reg >= 0`` (a voxel is marked seen exactly when it is indexed), so
        :meth:`from_dict` rebuilds it from the membership lists.
        """
        grouped = self._grouped()
        grid: dict[str, Any] | None
        if self._bound:
            grid = {
                "res": float(self._res),
                "lo": [float(value) for value in self._lo],
                "dims": [int(value) for value in self._dims],
                "n": int(self._n),
            }
        else:
            grid = None
        return {
            "schema": PATCH_SCHEMA_VERSION,
            "patch_size_m": float(self._patch_size),
            "grid": grid,
            "patch_ids": list(self._reg_ids),
            "cells": [[int(value) for value in cell] for cell in self._cells],
            "voxels": [
                [int(value) for value in grouped.get(registry, ())]
                for registry in range(len(self._reg_ids))
            ],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SurfacePatchIndex":
        """Rebuild an index written by :meth:`as_dict`, ready for ``update()``."""
        if not isinstance(payload, Mapping):
            raise TypeError("patch index payload must be a mapping")
        schema = payload.get("schema")
        if schema != PATCH_SCHEMA_VERSION:
            raise ValueError(f"unsupported patch index schema {schema!r}; expected {PATCH_SCHEMA_VERSION!r}")
        index = cls(float(payload.get("patch_size_m", DEFAULT_PATCH_SIZE_M)))

        grid = payload.get("grid")
        patch_ids = [str(value) for value in (payload.get("patch_ids") or ())]
        cells = [tuple(int(value) for value in cell) for cell in (payload.get("cells") or ())]
        voxels = [np.asarray(flat, dtype=np.int64).reshape(-1) for flat in (payload.get("voxels") or ())]
        if not (len(patch_ids) == len(cells) == len(voxels)):
            raise ValueError("patch index payload has inconsistent patch_ids/cells/voxels lengths")
        if grid is None:
            if patch_ids:
                raise ValueError("patch index payload has patches but no grid")
            return index
        index._bind_payload(grid)

        for cell in cells:
            if len(cell) != 3:
                raise ValueError(f"patch cell must have three coordinates, got {cell!r}")
        for registry, (patch_id, cell, flat) in enumerate(zip(patch_ids, cells, voxels)):
            if patch_id in index._id_to_reg:
                raise ValueError(f"duplicate patch id {patch_id!r} in payload")
            index._reg_ids.append(patch_id)
            index._cells.append(cell)
            index._id_to_reg[patch_id] = registry
            index._cell_to_reg[cell] = registry
            if flat.size:
                if bool(np.any(flat < 0)) or bool(np.any(flat >= index._n)):
                    raise ValueError(f"patch {patch_id!r} has voxel indices outside the grid")
                index._flat_reg[flat] = registry
                index._seen[flat] = True

        index._indexed = np.flatnonzero(index._flat_reg >= 0).astype(np.int64)
        index._check_membership_cells()
        return index

    def _bind_payload(self, grid: Mapping[str, Any]) -> None:
        """Restore the grid from an ``as_dict`` payload without a live map."""
        try:
            res = float(grid["res"])
            lo = np.asarray(grid["lo"], dtype=np.float64).reshape(-1)
            dims = np.asarray(grid["dims"], dtype=np.int64).reshape(-1)
            n = int(grid["n"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("patch index payload is missing its grid fingerprint") from exc
        if lo.shape != (3,) or dims.shape != (3,):
            raise ValueError("patch index grid lo/dims must be length-3 vectors")
        if int(dims[0] * dims[1] * dims[2]) != n:
            raise ValueError("patch index grid dims do not multiply to n")
        if not np.isfinite(res) or res <= 0.0 or not np.all(np.isfinite(lo)):
            raise ValueError("patch index grid values must be finite and res > 0")
        self._bound = True
        self._n = n
        self._res = res
        self._dims = dims
        self._lo = lo
        self._flat_reg = np.full(n, -1, dtype=np.int32)
        self._seen = np.zeros(n, dtype=bool)

    def _check_membership_cells(self) -> None:
        """Verify every stored voxel really falls into its patch's cell."""
        if not self._indexed.size:
            return
        cells = self._cells_of_flat(self._indexed)
        stored = np.asarray(self._cells, dtype=np.int64)[self._flat_reg[self._indexed]]
        if not np.array_equal(cells, stored):
            raise ValueError("patch index payload is inconsistent: a voxel falls outside its patch cell")


def _plane_normal(
    centres: np.ndarray,
    centroid: np.ndarray,
    map_centroid: np.ndarray,
) -> tuple[float, float, float] | None:
    """Outward local plane normal from the voxel-centre covariance.

    ``np.linalg.eigh`` on the ``3x3`` covariance; the eigenvector of the
    smallest eigenvalue is the normal.  ``None`` below three voxels or when the
    eigenvector degenerates to zero length.  The sign points away from
    ``map_centroid``; a zero projection is broken deterministically by forcing
    the first non-negligible component positive.
    """
    count = int(centres.shape[0])
    if count < 3:
        return None
    centred = centres - centroid
    covariance = (centred.T @ centred) / float(count - 1)
    _eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    normal = np.asarray(eigenvectors[:, 0], dtype=np.float64)
    length = float(np.linalg.norm(normal))
    if not math.isfinite(length) or length <= _EPS:
        return None
    normal = normal / length
    outward = float(np.dot(normal, centroid - map_centroid))
    if outward < 0.0:
        normal = -normal
    elif abs(outward) <= _EPS:
        for component in normal:
            if abs(float(component)) > _EPS:
                if component < 0.0:
                    normal = -normal
                break
    return (float(normal[0]), float(normal[1]), float(normal[2]))


__all__ = ["PATCH_ID_PREFIX", "SurfacePatchIndex"]
