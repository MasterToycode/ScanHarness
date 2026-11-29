"""Small 2-D A* for the mobile base, using only the online map surface points."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np

from ..mapping.voxel_map import VoxelMap


@dataclass(frozen=True)
class GridSpec:
    res_m: float = 0.05
    margin_m: float = 2.0
    robot_radius_m: float = 0.32


@dataclass
class BasePath:
    points_xy: np.ndarray
    length_m: float

    @property
    def ok(self) -> bool:
        return self.points_xy.shape[0] >= 1


class BaseGrid:
    def __init__(self, surface_points: np.ndarray, spec: GridSpec | None = None):
        self.spec = spec or GridSpec()
        pts = np.asarray(surface_points, dtype=np.float64)
        if pts.shape[0] == 0:
            pts = np.zeros((1, 3))
        xy = pts[:, :2]
        lo = xy.min(axis=0) - self.spec.margin_m
        hi = xy.max(axis=0) + self.spec.margin_m
        self.lo = lo
        self.hi = hi
        self.res = float(self.spec.res_m)
        self.nx = max(1, int(math.ceil((hi[0] - lo[0]) / self.res)))
        self.ny = max(1, int(math.ceil((hi[1] - lo[1]) / self.res)))
        self.occupied = np.zeros((self.nx, self.ny), dtype=bool)
        r = max(1, int(math.ceil(self.spec.robot_radius_m / self.res)))
        for x, y in xy:
            i = int((x - lo[0]) / self.res)
            j = int((y - lo[1]) / self.res)
            i0, i1 = max(0, i - r), min(self.nx, i + r + 1)
            j0, j1 = max(0, j - r), min(self.ny, j + r + 1)
            self.occupied[i0:i1, j0:j1] = True

    def world_to_cell(self, xy) -> tuple[int, int] | None:
        i = int((float(xy[0]) - self.lo[0]) / self.res)
        j = int((float(xy[1]) - self.lo[1]) / self.res)
        if 0 <= i < self.nx and 0 <= j < self.ny:
            return i, j
        return None

    def cell_to_world(self, cell) -> np.ndarray:
        i, j = cell
        return np.array([self.lo[0] + (i + 0.5) * self.res, self.lo[1] + (j + 0.5) * self.res])

    def nearest_free(self, cell, max_radius: int = 20):
        if cell is None:
            return None
        if not self.occupied[cell]:
            return cell
        i0, j0 = cell
        for r in range(1, max_radius + 1):
            for di in range(-r, r + 1):
                for dj in range(-r, r + 1):
                    if max(abs(di), abs(dj)) != r:
                        continue
                    i, j = i0 + di, j0 + dj
                    if 0 <= i < self.nx and 0 <= j < self.ny and not self.occupied[i, j]:
                        return i, j
        return None

    def plan(self, start_xy, goal_xy) -> BasePath:
        start = self.nearest_free(self.world_to_cell(start_xy))
        goal = self.nearest_free(self.world_to_cell(goal_xy))
        if start is None or goal is None:
            return BasePath(np.zeros((0, 2)), float("inf"))
        if start == goal:
            return BasePath(np.asarray([self.cell_to_world(start)]), 0.0)

        def h(c):
            return math.hypot(c[0] - goal[0], c[1] - goal[1])

        open_heap = [(h(start), 0.0, start)]
        g = {start: 0.0}
        parent = {}
        dirs = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
        while open_heap:
            _, cost, cur = heapq.heappop(open_heap)
            if cur == goal:
                break
            if cost > g.get(cur, float("inf")):
                continue
            for di, dj in dirs:
                ni, nj = cur[0] + di, cur[1] + dj
                if not (0 <= ni < self.nx and 0 <= nj < self.ny):
                    continue
                if self.occupied[ni, nj]:
                    continue
                step = math.sqrt(2.0) if di and dj else 1.0
                nc = cost + step * self.res
                if nc < g.get((ni, nj), float("inf")):
                    g[(ni, nj)] = nc
                    parent[(ni, nj)] = cur
                    heapq.heappush(open_heap, (nc + h((ni, nj)), nc, (ni, nj)))
        if goal not in g:
            return BasePath(np.zeros((0, 2)), float("inf"))
        cells = [goal]
        while cells[-1] != start:
            cells.append(parent[cells[-1]])
        cells.reverse()
        pts = np.asarray([self.cell_to_world(c) for c in cells])
        length = 0.0
        for a, b in zip(pts[:-1], pts[1:]):
            length += float(np.linalg.norm(b - a))
        return BasePath(pts, length)
