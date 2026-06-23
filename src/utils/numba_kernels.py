"""
Numba-compiled kernels for the MHD inner loops.

All functions are @njit (no Python objects, no GIL).
Called from FastMHDPlacer which handles the Python-level spatial hash
and array assembly.

First call compiles (~20-30s); subsequent calls are near-C speed.
"""
from __future__ import annotations

import numpy as np
import numba


# ---------------------------------------------------------------------------
# Internal helper: circle-circle intersection, writes into a pre-allocated
# output buffer.  Returns updated write-index n_out.
# ---------------------------------------------------------------------------

@numba.njit(cache=True)
def _circle_circle_intersect(
    x1: float, y1: float, r1: float,
    x2: float, y2: float, r2: float,
    eps: float,
    out: np.ndarray,  # shape (max_cands, 2), float64
    n_out: int,
) -> int:
    dx = x2 - x1
    dy = y2 - y1
    d2 = dx * dx + dy * dy
    if d2 < eps * eps:          # concentric
        return n_out
    d = np.sqrt(d2)
    if d > r1 + r2 + eps:       # too far apart
        return n_out
    diff = r1 - r2
    if diff < 0.0:
        diff = -diff
    if d < diff - eps:           # one inside the other
        return n_out

    a = (r1 * r1 - r2 * r2 + d2) / (2.0 * d)
    h2 = r1 * r1 - a * a
    if h2 < 0.0:
        h2 = 0.0
    h = np.sqrt(h2)

    mx = x1 + a * dx / d
    my = y1 + a * dy / d

    if h < eps:                 # tangent: one intersection
        if n_out < out.shape[0]:
            out[n_out, 0] = mx
            out[n_out, 1] = my
            n_out += 1
    else:
        # Perpendicular offset (note: sign flipped relative to standard formula
        # so that we get the two symmetric points)
        px = h * dy / d
        py = h * dx / d
        if n_out < out.shape[0]:
            out[n_out, 0] = mx + px
            out[n_out, 1] = my - py
            n_out += 1
        if n_out < out.shape[0]:
            out[n_out, 0] = mx - px
            out[n_out, 1] = my + py
            n_out += 1
    return n_out


# ---------------------------------------------------------------------------
# Candidate generation
# ---------------------------------------------------------------------------

@numba.njit(cache=True)
def generate_candidates_nb(
    front_x: np.ndarray,   # (F,)  frontier circle x-coords
    front_y: np.ndarray,   # (F,)
    front_r: np.ndarray,   # (F,)
    nbr_x: np.ndarray,     # (M,)  neighbour circles (union from spatial hash)
    nbr_y: np.ndarray,     # (M,)
    nbr_r: np.ndarray,     # (M,)
    r_new: float,
    L: float,
    eps: float,
    max_cands: int = 80000,
) -> np.ndarray:            # shape (K, 2)
    """
    Generate all candidate positions for a circle of radius r_new:
      A) circle-circle tangency: each frontier circle × each neighbour
      B) circle-wall tangency: each frontier circle × 4 walls
      C) 4 corner positions

    Returns a (K, 2) array of (x, y) candidate centres.
    Duplicates are not removed here (handled by uniqueness tolerance in scoring).
    """
    out = np.empty((max_cands, 2), dtype=np.float64)
    n = 0

    # C) Corner candidates
    corners_x = (r_new, L - r_new, r_new,       L - r_new)
    corners_y = (r_new, r_new,      L - r_new,  L - r_new)
    for k in range(4):
        if n < max_cands:
            out[n, 0] = corners_x[k]
            out[n, 1] = corners_y[k]
            n += 1

    F = front_x.shape[0]
    M = nbr_x.shape[0]

    for i in range(F):
        fx = front_x[i]
        fy = front_y[i]
        fr = front_r[i]
        sum_rf = fr + r_new
        sum_rf2 = sum_rf * sum_rf

        # B) Wall candidates -----------------------------------------------

        # left wall: x_new = r_new
        x_wall = r_new
        delta = sum_rf2 - (x_wall - fx) * (x_wall - fx)
        if delta >= 0.0:
            h = np.sqrt(delta)
            if n < max_cands:
                out[n, 0] = x_wall; out[n, 1] = fy + h; n += 1
            if n < max_cands:
                out[n, 0] = x_wall; out[n, 1] = fy - h; n += 1

        # right wall: x_new = L - r_new
        x_wall = L - r_new
        delta = sum_rf2 - (x_wall - fx) * (x_wall - fx)
        if delta >= 0.0:
            h = np.sqrt(delta)
            if n < max_cands:
                out[n, 0] = x_wall; out[n, 1] = fy + h; n += 1
            if n < max_cands:
                out[n, 0] = x_wall; out[n, 1] = fy - h; n += 1

        # bottom wall: y_new = r_new
        y_wall = r_new
        delta = sum_rf2 - (y_wall - fy) * (y_wall - fy)
        if delta >= 0.0:
            h = np.sqrt(delta)
            if n < max_cands:
                out[n, 0] = fx + h; out[n, 1] = y_wall; n += 1
            if n < max_cands:
                out[n, 0] = fx - h; out[n, 1] = y_wall; n += 1

        # top wall: y_new = L - r_new
        y_wall = L - r_new
        delta = sum_rf2 - (y_wall - fy) * (y_wall - fy)
        if delta >= 0.0:
            h = np.sqrt(delta)
            if n < max_cands:
                out[n, 0] = fx + h; out[n, 1] = y_wall; n += 1
            if n < max_cands:
                out[n, 0] = fx - h; out[n, 1] = y_wall; n += 1

        # A) Circle-circle intersections ------------------------------------
        r1 = fr + r_new  # virtual radius for new circle tangent to frontier i
        for j in range(M):
            r2 = nbr_r[j] + r_new  # virtual radius for new circle tangent to neighbour j
            n = _circle_circle_intersect(
                fx, fy, r1,
                nbr_x[j], nbr_y[j], r2,
                eps, out, n,
            )

    return out[:n]


# ---------------------------------------------------------------------------
# Filtering + scoring (one pass)
# ---------------------------------------------------------------------------

@numba.njit(cache=True)
def filter_and_score_nb(
    candidates: np.ndarray,     # (K, 2)  candidate centres
    check_x: np.ndarray,        # (M,)    placed circles to check against
    check_y: np.ndarray,
    check_r: np.ndarray,
    r_new: float,
    L: float,
    eps: float,
    contact_eps: float,
) -> tuple:                     # (valid bool[K], scores int32[K])
    """
    For each candidate (cx, cy):
      1. In-box check
      2. No-overlap check against check circles
      3. Hole-degree count (circle contacts + wall contacts)

    Returns (valid, scores) arrays of length K.
    """
    K = candidates.shape[0]
    valid = np.zeros(K, dtype=numba.boolean)
    scores = np.zeros(K, dtype=np.int32)
    M = check_x.shape[0]

    r_lo = r_new - eps
    r_hi = L - r_new + eps

    for k in range(K):
        cx = candidates[k, 0]
        cy = candidates[k, 1]

        # Fast in-box rejection
        if cx < r_lo or cx > r_hi or cy < r_lo or cy > r_hi:
            continue

        ok = True
        hd = 0

        for m in range(M):
            dx = cx - check_x[m]
            dy = cy - check_y[m]
            d2 = dx * dx + dy * dy
            sum_r = r_new + check_r[m]
            threshold = sum_r - eps

            if d2 < threshold * threshold:   # overlap
                ok = False
                break

            # Contact detection (combined with overlap loop to avoid re-sqrt)
            d = np.sqrt(d2)
            if d - sum_r <= contact_eps and sum_r - d <= contact_eps:
                hd += 1

        if not ok:
            continue

        # Wall contacts
        if cx - r_new <= contact_eps and r_new - cx <= contact_eps:
            hd += 1
        if cx - (L - r_new) <= contact_eps and (L - r_new) - cx <= contact_eps:
            hd += 1
        if cy - r_new <= contact_eps and r_new - cy <= contact_eps:
            hd += 1
        if cy - (L - r_new) <= contact_eps and (L - r_new) - cy <= contact_eps:
            hd += 1

        valid[k] = True
        scores[k] = hd

    return valid, scores
