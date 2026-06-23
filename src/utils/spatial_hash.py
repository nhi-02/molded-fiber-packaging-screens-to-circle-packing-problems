"""
Spatial hash grid for fast neighbour queries in 2-D circle packing.

The domain [0, L] x [0, L] is divided into a regular grid of cells.
Each cell stores the IDs of circles whose centres fall in that cell.
"""
from __future__ import annotations
import math
from collections import defaultdict
from typing import Dict, List, Set, Tuple


class SpatialHash:
    """
    Grid-based spatial hash for 2-D circles.

    Parameters
    ----------
    L : float
        Side length of the square domain.
    cell_size : float
        Grid cell side length.  Should equal 2 * R_MAX so that a single
        cell-range query captures all potential colliders.
    """

    def __init__(self, L: float, cell_size: float) -> None:
        self.L = L
        self.cell_size = cell_size
        self.n_cells = math.ceil(L / cell_size)  # cells per axis

        # cell_idx -> list of circle IDs in that cell
        self._grid: Dict[int, List[int]] = defaultdict(list)

        # circle_id -> (x, y, r, cell_idx)
        self._circles: Dict[int, Tuple[float, float, float, int]] = {}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _cell_xy(self, x: float, y: float) -> Tuple[int, int]:
        """Grid (col, row) for a point — clamped to valid range."""
        col = min(int(x / self.cell_size), self.n_cells - 1)
        row = min(int(y / self.cell_size), self.n_cells - 1)
        return col, row

    def _flat(self, col: int, row: int) -> int:
        """Flat cell index from (col, row)."""
        return row * self.n_cells + col

    def _cell_index(self, x: float, y: float) -> int:
        col, row = self._cell_xy(x, y)
        return self._flat(col, row)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def insert(self, circle_id: int, x: float, y: float, r: float) -> None:
        """Register a circle in the grid."""
        idx = self._cell_index(x, y)
        self._grid[idx].append(circle_id)
        self._circles[circle_id] = (x, y, r, idx)

    def remove(self, circle_id: int) -> None:
        """Remove a circle (used only if we ever need to undo placements)."""
        if circle_id not in self._circles:
            return
        x, y, r, idx = self._circles.pop(circle_id)
        lst = self._grid[idx]
        try:
            lst.remove(circle_id)
        except ValueError:
            pass

    def query_neighbors(
        self, x: float, y: float, search_radius: float
    ) -> List[int]:
        """
        Return circle IDs whose cells are within search_radius of (x, y).

        This is a conservative over-approximation (cell-level, not exact).
        The caller must still verify actual distance.
        """
        col0, row0 = self._cell_xy(x, y)
        cell_range = math.ceil(search_radius / self.cell_size)

        result: List[int] = []
        for dr in range(-cell_range, cell_range + 1):
            for dc in range(-cell_range, cell_range + 1):
                col = col0 + dc
                row = row0 + dr
                if 0 <= col < self.n_cells and 0 <= row < self.n_cells:
                    idx = self._flat(col, row)
                    result.extend(self._grid.get(idx, []))
        return result

    def get_circle(self, circle_id: int) -> Tuple[float, float, float]:
        """Return (x, y, r) for a stored circle."""
        x, y, r, _ = self._circles[circle_id]
        return x, y, r

    def all_circles(self) -> List[Tuple[int, float, float, float]]:
        """Return list of (id, x, y, r) for every stored circle."""
        return [(cid, *self.get_circle(cid)) for cid in self._circles]

    def __len__(self) -> int:
        return len(self._circles)

    # ------------------------------------------------------------------
    # Density grid helpers
    # ------------------------------------------------------------------

    def compute_density_grid(
        self, density_cell_size: float | None = None
    ) -> Tuple[List[List[float]], float]:
        """
        Return a 2-D density grid (count of circle centres per cell) and
        the cell_size used.  Uses the hash's own cell_size by default.
        """
        cs = density_cell_size or self.cell_size
        n = math.ceil(self.L / cs)
        grid = [[0.0] * n for _ in range(n)]

        for cid, x, y, r in self.all_circles():
            col = min(int(x / cs), n - 1)
            row = min(int(y / cs), n - 1)
            grid[row][col] += 1.0

        return grid, cs

    def low_density_cells(
        self, top_k: int = 10, density_cell_size: float | None = None
    ) -> List[Tuple[int, int, float]]:
        """
        Return the top_k least-dense cells as (row, col, count).
        Cells at the very boundary are included.
        """
        grid, cs = self.compute_density_grid(density_cell_size)
        n = len(grid)
        cells = []
        for row in range(n):
            for col in range(n):
                cells.append((row, col, grid[row][col]))
        cells.sort(key=lambda c: c[2])
        return cells[:top_k]

    def circles_near_cell(
        self,
        row: int,
        col: int,
        density_cell_size: float | None = None,
    ) -> List[int]:
        """
        Circle IDs whose centres are inside cell (row, col) or its 8 neighbours.
        """
        cs = density_cell_size or self.cell_size
        cx = (col + 0.5) * cs
        cy = (row + 0.5) * cs
        return self.query_neighbors(cx, cy, cs * 1.5)
