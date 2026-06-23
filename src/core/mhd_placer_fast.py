"""
FastMHDPlacer — drop-in replacement for MHDPlacer using Numba kernels.

Interface is identical to MHDPlacer.place() so TabuSearch can swap between
the two without any other changes.

Architecture

Python layer  : spatial hash queries, array assembly, result construction
Numba layer   : candidate generation, overlap filtering, hole-degree scoring

First call triggers Numba compilation (~20-30 s).  Use warm_up() to do this
before the TS loop so the first real evaluation is not penalised.
"""
from __future__ import annotations

import logging
import math
import time
from typing import List, Optional, Sequence

import numpy as np

from src.config import Stage1Config, DEFAULT_CONFIG
from src.utils.geometry import circle_in_box
from src.core.mhd_placer import MHDResult, PlacedCircle
from src.utils.numba_kernels import generate_candidates_nb, filter_and_score_nb
from src.utils.spatial_hash import SpatialHash

logger = logging.getLogger(__name__)

# Cap on the number of neighbour circles passed to Numba per placement.
# Prevents degenerate O(F×M) blow-up in dense packings.
_MAX_NBR = 300


class FastMHDPlacer:
    """
    MHD placer accelerated with Numba-compiled inner loops.

    Parameters

    cfg : Stage1Config
    """

    def __init__(self, cfg: Stage1Config = DEFAULT_CONFIG) -> None:
        self.cfg = cfg
        self._warmed = False

    # Warm-up (trigger Numba JIT compilation)

    def warm_up(self) -> None:
        """
        Call this once before the TS loop to pre-compile Numba kernels.
        Takes ~20-30 s on first run; subsequent process runs use the cache.
        """
        if self._warmed:
            return
        logger.info("Warming up Numba kernels (first-time compilation) …")
        t0 = time.perf_counter()

        dummy_f = np.array([1.0, 2.0], dtype=np.float64)
        dummy_n = np.array([3.0, 4.0], dtype=np.float64)
        dummy_r = np.array([0.4, 0.4], dtype=np.float64)
        cands = generate_candidates_nb(
            dummy_f, dummy_f, dummy_r,
            dummy_n, dummy_n, dummy_r,
            0.4, 10.0, 1e-9,
        )
        filter_and_score_nb(cands, dummy_n, dummy_n, dummy_r, 0.4, 10.0, 1e-9, 1e-6)

        elapsed = time.perf_counter() - t0
        logger.info("Numba warm-up done in %.1f s.", elapsed)
        self._warmed = True

    # Public interface (same as MHDPlacer)

    def place(
        self,
        radii_sequence: Sequence[float],
        original_indices: Optional[Sequence[int]] = None,
        compute_density: bool = True,
        print_every: int = 0,
    ) -> MHDResult:
        """Run fast MHD placement. Returns MHDResult (identical schema)."""
        if not self._warmed:
            self.warm_up()

        t0 = time.perf_counter()
        cfg = self.cfg
        L = cfg.BOX_SIZE
        eps = cfg.GEOM_EPS
        contact_eps = cfg.CONTACT_EPS
        R_MAX = cfg.R_MAX
        MAX_F = cfg.MAX_FRONTIER_SIZE

        radii = np.asarray(radii_sequence, dtype=np.float64)
        N = len(radii)
        orig_idx = (
            np.asarray(original_indices, dtype=np.int32)
            if original_indices is not None
            else np.arange(N, dtype=np.int32)
        )

        sh = SpatialHash(L, cfg.SPATIAL_CELL_SIZE)

        placed: List[PlacedCircle] = []
        skipped: List[int] = []
        total_area = 0.0
        frontier: List[int] = []   # indices into placed[]
        n_stop = N

        # Pre-allocate coordinate arrays (indexed by placed-circle-ID)
        px = np.empty(N, dtype=np.float64)
        py = np.empty(N, dtype=np.float64)
        pr = np.empty(N, dtype=np.float64)

        # First circle: bottom-left corner
        r0 = float(radii[0])
        if circle_in_box(r0, r0, r0, L):
            cid = 0
            placed.append(PlacedCircle(0, int(orig_idx[0]), r0, r0, r0))
            px[cid] = r0; py[cid] = r0; pr[cid] = r0
            sh.insert(cid, r0, r0, r0)
            frontier.append(cid)
            total_area += math.pi * r0 * r0
            start_idx = 1
        else:
            skipped.append(0)
            n_stop = 0
            start_idx = 1

        # Main placement loop
        search_r = 2.0 * (R_MAX + 0.60 + eps)   # conservative: covers all tangent positions
        _t_loop = time.perf_counter()

        for seq_pos in range(start_idx, N):
            if print_every and seq_pos % print_every == 0:
                elapsed = time.perf_counter() - _t_loop
                print(f"  [{seq_pos:>6}/{N}]  placed={len(placed)}  {elapsed:.1f}s", flush=True)
            r_new = float(radii[seq_pos])

            if not placed:
                skipped.append(seq_pos)
                if n_stop == N:
                    n_stop = seq_pos
                continue

            # Collect frontier arrays
            F = min(len(frontier), MAX_F)
            fids = frontier[-F:]          # most-recent F circle indices
            front_x = px[fids]
            front_y = py[fids]
            front_r = pr[fids]

            # Collect neighbour circles via spatial hash
            # Union of neighbours of all frontier circles + 4 corners
            nbr_id_set: set = set()

            for fid in fids:
                for nid in sh.query_neighbors(float(px[fid]), float(py[fid]), search_r):
                    nbr_id_set.add(nid)

            # Also query 4 corner positions (wall candidates near corners need this)
            for (cx_q, cy_q) in ((r_new, r_new), (L - r_new, r_new),
                                   (r_new, L - r_new), (L - r_new, L - r_new)):
                for nid in sh.query_neighbors(cx_q, cy_q, r_new + R_MAX + eps):
                    nbr_id_set.add(nid)

            # Cap neighbour count to prevent Numba array blow-up
            nbr_ids = sorted(nbr_id_set)[:_MAX_NBR]

            if nbr_ids:
                nbr_x = px[nbr_ids]
                nbr_y = py[nbr_ids]
                nbr_r = pr[nbr_ids]
            else:
                nbr_x = np.empty(0, dtype=np.float64)
                nbr_y = np.empty(0, dtype=np.float64)
                nbr_r = np.empty(0, dtype=np.float64)

            # Generate candidates (Numba)
            candidates = generate_candidates_nb(
                front_x, front_y, front_r,
                nbr_x, nbr_y, nbr_r,
                r_new, L, eps,
            )

            if candidates.shape[0] == 0:
                skipped.append(seq_pos)
                if n_stop == N:
                    n_stop = seq_pos
                continue

            # Build check set: frontier ∪ neighbours
            check_ids = sorted(set(fids) | set(nbr_ids))
            if check_ids:
                check_x = px[check_ids]
                check_y = py[check_ids]
                check_r = pr[check_ids]
            else:
                check_x = np.empty(0, dtype=np.float64)
                check_y = np.empty(0, dtype=np.float64)
                check_r = np.empty(0, dtype=np.float64)

            # Filter + score (Numba)
            valid_mask, scores = filter_and_score_nb(
                candidates, check_x, check_y, check_r,
                r_new, L, eps, contact_eps,
            )

            valid_idx = np.where(valid_mask)[0]
            if valid_idx.shape[0] == 0:
                skipped.append(seq_pos)
                if n_stop == N:
                    n_stop = seq_pos
                continue

            # Pick best: max score, then tie-break
            best_x, best_y = self._pick_best(candidates, scores, valid_idx, r_new)

            # Record placement
            cid = len(placed)
            placed.append(PlacedCircle(
                id_in_sequence=seq_pos,
                original_index=int(orig_idx[seq_pos]),
                r=r_new, x=best_x, y=best_y,
            ))
            px[cid] = best_x
            py[cid] = best_y
            pr[cid] = r_new
            sh.insert(cid, best_x, best_y, r_new)
            total_area += math.pi * r_new * r_new

            frontier.append(cid)
            if len(frontier) > MAX_F:
                frontier.pop(0)

        # Build result
        box_area = L * L
        porosity = float(total_area / box_area)
        runtime = time.perf_counter() - t0

        result = MHDResult(
            porosity=porosity,
            placed_count=len(placed),
            skipped_count=len(skipped),
            n_stop=n_stop if skipped else len(placed),
            placed_circles=placed,
            skipped_indices=skipped,
            total_circle_area=float(total_area),
            runtime_sec=runtime,
        )

        if compute_density:
            self._fill_density(result, sh)

        return result

    # Tie-breaking

    @staticmethod
    def _pick_best(
        candidates: np.ndarray,
        scores: np.ndarray,
        valid_idx: np.ndarray,
        r_new: float,
    ):
        best_score = int(scores[valid_idx].max())
        tied = valid_idx[scores[valid_idx] == best_score]

        best_i = int(tied[0])
        bx, by = candidates[best_i, 0], candidates[best_i, 1]

        for ti in tied[1:]:
            cx, cy = candidates[ti, 0], candidates[ti, 1]
            if cy < by or (cy == by and cx < bx):
                bx, by, best_i = cx, cy, int(ti)

        return bx, by

    # Density helpers (identical to MHDPlacer)

    def _fill_density(self, result: MHDResult, sh: SpatialHash) -> None:
        grid, _ = sh.compute_density_grid()
        result.density_grid = grid
        result.low_density_cells = sh.low_density_cells(top_k=20)
