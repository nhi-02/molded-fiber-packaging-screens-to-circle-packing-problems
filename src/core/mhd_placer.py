"""
Max Hole Degree (MHD) circle placer.

Given an ordered sequence of radii, places each circle at the candidate
position that maximises the number of contacts (Hole Degree).  Circles
that cannot be placed are recorded as skipped.

Stage-1 contract
----------------
* No LSTM, no surrogate — every placement decision is deterministic and exact.
* The placer is a pure function of the input sequence; it holds no persistent
  state between calls.  This makes it safe to call from Tabu Search workers.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from src.config import Stage1Config, DEFAULT_CONFIG
from src.utils.geometry import (
    circle_in_box,
    circles_overlap,
    circle_circle_intersections,
    candidate_circle_wall,
    corner_candidates,
    hole_degree,
    dist_sq,
    dist,
)
from src.utils.spatial_hash import SpatialHash


# Result dataclass

@dataclass
class PlacedCircle:
    id_in_sequence: int      # position in the supplied radii_sequence
    original_index: int      # index into base_radii array (before permutation)
    r: float
    x: float
    y: float


@dataclass
class MHDResult:
    porosity: float
    placed_count: int
    skipped_count: int
    n_stop: int              # first skipped index (or placed_count if none skipped)
    placed_circles: List[PlacedCircle]
    skipped_indices: List[int]
    total_circle_area: float
    runtime_sec: float
    # Optional extras filled by compute_density_info()
    density_grid: Optional[List[List[float]]] = None
    low_density_cells: Optional[List[Tuple[int, int, float]]] = None


# MHDPlacer

class MHDPlacer:
    """
    Places circles using the Max Hole Degree heuristic.

    Parameters
    ----------
    cfg : Stage1Config
        Configuration object (box size, epsilons, frontier cap, …).
    """

    def __init__(self, cfg: Stage1Config = DEFAULT_CONFIG) -> None:
        self.cfg = cfg

    # Public interface

    def place(
        self,
        radii_sequence: Sequence[float],
        original_indices: Optional[Sequence[int]] = None,
        compute_density: bool = True,
    ) -> MHDResult:
        """
        Run MHD placement for the given ordered sequence of radii.

        Parameters
        ----------
        radii_sequence :
            Ordered list/array of radii to attempt placing.
        original_indices :
            Mapping from position → index in base_radii.  If None, assumed
            to be identity (0, 1, 2, …).
        compute_density :
            Whether to compute the density grid after placement (needed by TS).

        Returns
        -------
        MHDResult
        """
        t0 = time.perf_counter()
        cfg = self.cfg
        L = cfg.BOX_SIZE
        eps = cfg.GEOM_EPS
        contact_eps = cfg.CONTACT_EPS
        R_MAX = cfg.R_MAX

        radii = list(radii_sequence)
        N = len(radii)
        if original_indices is None:
            orig_idx = list(range(N))
        else:
            orig_idx = list(original_indices)

        # Spatial hash for fast collision queries
        sh = SpatialHash(L, cfg.SPATIAL_CELL_SIZE)

        placed: List[PlacedCircle] = []
        skipped: List[int] = []
        total_area = 0.0
        # Frontier: recent / non-buried circles used to generate candidates.
        # We keep a capped deque of placed circle IDs.
        frontier: List[int] = []   # circle IDs (= placed list indices)

        n_stop = N  # will be updated on first skip

        # Place first circle at bottom-left corner
        r0 = radii[0]
        if not circle_in_box(r0, r0, r0, L):
            # r0 too large for box — skip and continue
            skipped.append(0)
            n_stop = 0
            start_idx = 1
        else:
            c0 = PlacedCircle(
                id_in_sequence=0,
                original_index=orig_idx[0],
                r=r0, x=r0, y=r0,
            )
            placed.append(c0)
            sh.insert(0, r0, r0, r0)
            frontier.append(0)
            total_area += math.pi * r0 * r0
            start_idx = 1

        # Main loop
        for seq_pos in range(start_idx, N):
            r_new = radii[seq_pos]

            # Generate candidate positions
            candidates = self._generate_candidates(
                r_new, placed, frontier, sh, L, eps, R_MAX, contact_eps
            )

            # Filter valid candidates
            valid = self._filter_candidates(candidates, r_new, sh, L, eps, R_MAX)

            if not valid:
                skipped.append(seq_pos)
                if n_stop == N:
                    n_stop = seq_pos
                continue

            # Score candidates by Hole Degree, break ties
            best_x, best_y = self._pick_best(valid, r_new, placed, sh, L, contact_eps, R_MAX)

            # Record placement
            cid = len(placed)
            pc = PlacedCircle(
                id_in_sequence=seq_pos,
                original_index=orig_idx[seq_pos],
                r=r_new, x=best_x, y=best_y,
            )
            placed.append(pc)
            sh.insert(cid, best_x, best_y, r_new)
            total_area += math.pi * r_new * r_new

            # Update frontier (cap to MAX_FRONTIER_SIZE)
            frontier.append(cid)
            if len(frontier) > cfg.MAX_FRONTIER_SIZE:
                frontier.pop(0)

        # Compute porosity
        box_area = L * L
        porosity = total_area / box_area

        runtime = time.perf_counter() - t0

        result = MHDResult(
            porosity=porosity,
            placed_count=len(placed),
            skipped_count=len(skipped),
            n_stop=n_stop if skipped else len(placed),
            placed_circles=placed,
            skipped_indices=skipped,
            total_circle_area=total_area,
            runtime_sec=runtime,
        )

        if compute_density:
            self._fill_density(result, sh)

        return result

    # Candidate generation

    def _generate_candidates(
        self,
        r_new: float,
        placed: List[PlacedCircle],
        frontier: List[int],
        sh: SpatialHash,
        L: float,
        eps: float,
        R_MAX: float,
        contact_eps: float,
    ) -> List[Tuple[float, float]]:
        """
        Generate all candidate centre positions for a circle of radius r_new.
        Sources:
          A) Tangent to two existing circles (via circle-circle intersection)
          B) Tangent to one existing circle + one wall
          C) Four corner positions
        """
        candidates: Set[Tuple[float, float]] = set()
        cfg = self.cfg

        # Helper: round to avoid near-duplicate candidates
        def _snap(x: float, y: float) -> Tuple[float, float]:
            return (round(x, 9), round(y, 9))

        # Corner candidates (C)
        if cfg.CORNER_CANDIDATES:
            for pt in corner_candidates(r_new, L):
                candidates.add(_snap(*pt))

        # Use frontier circles as the source set for candidate generation
        frontier_circles = [placed[fid] for fid in frontier]

        # For each frontier circle, also pull its spatial neighbours to form pairs
        # This avoids O(n^2) while still covering the geometrically relevant pairs.
        search_r = r_new + R_MAX + eps
        for fc in frontier_circles:
            # (B) Circle + wall candidates
            for pt in candidate_circle_wall(fc.x, fc.y, fc.r, r_new, L, eps):
                candidates.add(_snap(*pt))

            # (A) Circle-circle candidates: pair fc with its neighbours
            neighbor_ids = sh.query_neighbors(fc.x, fc.y, search_r * 2)
            for nid in neighbor_ids:
                if nid >= len(placed):
                    continue
                nc = placed[nid]
                # virtual radii: distance between centres must equal r_fc + r_new and r_nc + r_new
                pts = circle_circle_intersections(
                    fc.x, fc.y, fc.r + r_new,
                    nc.x, nc.y, nc.r + r_new,
                    eps,
                )
                for pt in pts:
                    candidates.add(_snap(*pt))

        return list(candidates)

    # Filtering

    def _filter_candidates(
        self,
        candidates: List[Tuple[float, float]],
        r_new: float,
        sh: SpatialHash,
        L: float,
        eps: float,
        R_MAX: float,
    ) -> List[Tuple[float, float]]:
        """Return candidates that are inside the box and do not overlap any placed circle."""
        valid = []
        search_r = r_new + R_MAX + eps

        for (cx, cy) in candidates:
            if not circle_in_box(cx, cy, r_new, L):
                continue

            # Check collision using spatial hash (avoids O(n) scan)
            neighbor_ids = sh.query_neighbors(cx, cy, search_r)
            overlap = False
            for nid in neighbor_ids:
                nx, ny, nr = sh.get_circle(nid)
                if circles_overlap(cx, cy, r_new, nx, ny, nr, eps):
                    overlap = True
                    break
            if not overlap:
                valid.append((cx, cy))

        return valid

    # Scoring / tie-breaking

    def _pick_best(
        self,
        valid: List[Tuple[float, float]],
        r_new: float,
        placed: List[PlacedCircle],
        sh: SpatialHash,
        L: float,
        contact_eps: float,
        R_MAX: float,
    ) -> Tuple[float, float]:
        """
        Among valid candidates, return the one with the highest Hole Degree.
        Tie-breaking: lower y, then lower x, then closer to (r_new, r_new).
        """
        search_r = r_new + R_MAX + contact_eps * 10

        best_score = (-1, float('inf'), float('inf'), float('inf'))
        best_pt = valid[0]

        for (cx, cy) in valid:
            # Build neighbour list for hole_degree (only circles close enough)
            neighbor_ids = sh.query_neighbors(cx, cy, search_r)
            neighbors = [sh.get_circle(nid) for nid in neighbor_ids]

            hd = hole_degree(cx, cy, r_new, neighbors, L, contact_eps)

            # tie-break: (hd desc, y asc, x asc, dist-to-origin asc)
            d_origin = dist_sq(cx, cy, r_new, r_new)
            score = (hd, -cy, -cx, -d_origin)

            if score > best_score:
                best_score = score
                best_pt = (cx, cy)

        return best_pt

    # Density helpers

    def _fill_density(self, result: MHDResult, sh: SpatialHash) -> None:
        grid, _ = sh.compute_density_grid()
        result.density_grid = grid
        result.low_density_cells = sh.low_density_cells(top_k=20)
