"""
Pure geometric primitives for circle-packing.
No mutable state; all functions are stateless.
"""
from __future__ import annotations
import math
from typing import List, Tuple, Optional

# Default epsilon for floating-point comparisons
_EPS = 1e-9


def dist_sq(x1: float, y1: float, x2: float, y2: float) -> float:
    """Squared Euclidean distance between two points."""
    dx, dy = x1 - x2, y1 - y2
    return dx * dx + dy * dy


def dist(x1: float, y1: float, x2: float, y2: float) -> float:
    """Euclidean distance between two points."""
    return math.sqrt(dist_sq(x1, y1, x2, y2))


def circle_in_box(x: float, y: float, r: float, L: float) -> bool:
    """True iff circle (x, y, r) fits entirely inside [0, L] x [0, L]."""
    return (r <= x <= L - r) and (r <= y <= L - r)


def circles_overlap(
    x1: float, y1: float, r1: float,
    x2: float, y2: float, r2: float,
    eps: float = _EPS,
) -> bool:
    """
    True iff two circles overlap (intersect or one inside the other).
    Touching (distance == r1+r2) is NOT considered overlap.
    """
    sum_r = r1 + r2
    return dist_sq(x1, y1, x2, y2) < (sum_r - eps) ** 2


def circle_circle_intersections(
    x1: float, y1: float, r1: float,
    x2: float, y2: float, r2: float,
    eps: float = _EPS,
) -> List[Tuple[float, float]]:
    """
    Intersection points of two circles.
    Returns 0, 1, or 2 points as a list of (x, y) tuples.
    """
    d2 = dist_sq(x1, y1, x2, y2)
    d = math.sqrt(d2)

    if d < eps:                        # concentric
        return []
    if d > r1 + r2 + eps:             # too far apart
        return []
    if d < abs(r1 - r2) - eps:        # one inside the other
        return []

    a = (r1 * r1 - r2 * r2 + d2) / (2.0 * d)
    h2 = r1 * r1 - a * a
    if h2 < 0.0:
        h2 = 0.0
    h = math.sqrt(h2)

    # Midpoint along line between centres
    mx = x1 + a * (x2 - x1) / d
    my = y1 + a * (y2 - y1) / d

    if h < eps:
        return [(mx, my)]

    dx = h * (y2 - y1) / d
    dy = h * (x2 - x1) / d
    return [(mx + dx, my - dy), (mx - dx, my + dy)]


def candidate_circle_wall(
    x_old: float, y_old: float, r_old: float,
    r_new: float,
    L: float,
    eps: float = _EPS,
) -> List[Tuple[float, float]]:
    """
    Candidate centres where a new circle (r_new) would be tangent to both
    an existing circle and one of the four box walls.

    For each wall the fixed coordinate of the new centre is determined by r_new,
    and the free coordinate is solved from the tangency equation.

    Returns a list of (x, y) candidates (may be empty).
    """
    candidates: List[Tuple[float, float]] = []
    sum_r = r_old + r_new

    # left wall:  x_new = r_new
    x_new = r_new
    delta = sum_r * sum_r - (x_new - x_old) ** 2
    if delta >= 0:
        h = math.sqrt(max(delta, 0.0))
        for y_new in (y_old + h, y_old - h):
            candidates.append((x_new, y_new))

    # right wall: x_new = L - r_new
    x_new = L - r_new
    delta = sum_r * sum_r - (x_new - x_old) ** 2
    if delta >= 0:
        h = math.sqrt(max(delta, 0.0))
        for y_new in (y_old + h, y_old - h):
            candidates.append((x_new, y_new))

    # bottom wall: y_new = r_new
    y_new = r_new
    delta = sum_r * sum_r - (y_new - y_old) ** 2
    if delta >= 0:
        h = math.sqrt(max(delta, 0.0))
        for x_new in (x_old + h, x_old - h):
            candidates.append((x_new, y_new))

    # top wall: y_new = L - r_new
    y_new = L - r_new
    delta = sum_r * sum_r - (y_new - y_old) ** 2
    if delta >= 0:
        h = math.sqrt(max(delta, 0.0))
        for x_new in (x_old + h, x_old - h):
            candidates.append((x_new, y_new))

    return candidates


def corner_candidates(r_new: float, L: float) -> List[Tuple[float, float]]:
    """
    Four corner positions where a circle of radius r_new touches two walls.
    Always valid as long as 2*r_new <= L.
    """
    return [
        (r_new, r_new),
        (L - r_new, r_new),
        (r_new, L - r_new),
        (L - r_new, L - r_new),
    ]


def hole_degree(
    cx: float, cy: float, r_new: float,
    neighbors: List[Tuple[float, float, float]],  # (x, y, r) of placed circles
    L: float,
    contact_eps: float = 1e-6,
) -> int:
    """
    Number of "contacts" for a candidate position (cx, cy, r_new).

    A contact is:
      - An existing circle whose centre distance equals r_new + r_old (within contact_eps)
      - A wall: left (x=r_new), right (x=L-r_new), bottom (y=r_new), top (y=L-r_new)
    """
    count = 0

    for (ox, oy, or_) in neighbors:
        d = dist(cx, cy, ox, oy)
        if abs(d - (r_new + or_)) <= contact_eps:
            count += 1

    if abs(cx - r_new) <= contact_eps:
        count += 1
    if abs(cx - (L - r_new)) <= contact_eps:
        count += 1
    if abs(cy - r_new) <= contact_eps:
        count += 1
    if abs(cy - (L - r_new)) <= contact_eps:
        count += 1

    return count
