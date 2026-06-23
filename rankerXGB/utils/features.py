"""
Feature extraction for XGBoost Ranker.

FEATURE_COLS is the single source of truth for model inputs.
Any column NOT in FEATURE_COLS must never be used as a model input.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Single source of truth: 16 model input features
# ---------------------------------------------------------------------------
FEATURE_COLS: List[str] = [
    # A. Radius features (4)
    "radius_a",
    "radius_b",
    "radius_diff",
    "radius_ratio",
    # B. Position features (3)
    "pos_a_norm",
    "pos_b_norm",
    "pos_distance_norm",
    # C. Move type (1)
    "move_type_id",
    # D. Parent context (4)
    "parent_porosity",
    "iteration",
    "iterations_since_best",
    "neighbor_id",
    # E. Window stats around pos_a and pos_b (4)
    "window_mean_a",
    "window_std_a",
    "window_mean_b",
    "window_std_b",
]
assert len(FEATURE_COLS) == 16


def build_parent_porosity_map(
    samples: List[Dict],
) -> Tuple[Dict[int, float], Dict[int, int]]:
    """
    Single forward pass over samples (sorted by sample_id) to compute,
    for each iteration i:
      parent_porosity_by_iter[i]  = best porosity seen BEFORE iteration i
      last_best_iter_by_iter[i]   = iteration where that best was achieved

    Invariant for iteration 0: parent_porosity = 0.0, last_best_iter = 0.
    """
    iter_groups: Dict[int, List[Dict]] = defaultdict(list)
    for s in samples:
        iter_groups[s["iteration"]].append(s)

    parent_porosity_by_iter: Dict[int, float] = {}
    last_best_iter_by_iter:  Dict[int, int]   = {}

    current_best      = 0.0
    current_best_iter = 0

    for it in sorted(iter_groups.keys()):
        # Record state BEFORE processing this iteration
        parent_porosity_by_iter[it] = current_best
        last_best_iter_by_iter[it]  = current_best_iter

        # Update best with what was discovered in this iteration
        for s in sorted(iter_groups[it], key=lambda x: x["sample_id"]):
            if s.get("is_best_so_far", False) and s["porosity"] > current_best:
                current_best      = s["porosity"]
                current_best_iter = it

    return parent_porosity_by_iter, last_best_iter_by_iter


def extract_features_single(
    sample_meta: Dict,
    order: np.ndarray,
    parent_porosity: float,
    last_best_iter: int,
    radii_global: np.ndarray,
    move_type_map: Dict[str, int],
    window_radius: int = 50,
) -> Optional[Dict]:
    """
    Extract all 16 features + passthrough metadata for one sample.
    Returns None for samples that should be excluded:
      - move_type not in move_type_map (e.g. 'window_shuffle', 'initial')
      - missing pos_a or pos_b in move_detail
    """
    move_type = sample_meta.get("move_type", "")
    if move_type not in move_type_map:
        return None

    move_detail = sample_meta.get("move_detail", {})
    if move_type == "window_shuffle":
        # window_shuffle has window_start / window_end instead of pos_a / pos_b
        if "window_start" not in move_detail or "window_end" not in move_detail:
            return None
        pos_a = int(move_detail["window_start"])
        pos_b = int(move_detail["window_end"])
    else:
        if "pos_a" not in move_detail or "pos_b" not in move_detail:
            return None
        pos_a = int(move_detail["pos_a"])
        pos_b = int(move_detail["pos_b"])
    N     = len(order)

    # A. Radius features
    r_a = float(radii_global[order[pos_a]])
    r_b = float(radii_global[order[pos_b]])
    radius_diff  = abs(r_a - r_b)
    radius_ratio = min(r_a, r_b) / max(r_a, r_b) if max(r_a, r_b) > 0 else 1.0

    # B. Position features
    pos_a_norm        = pos_a / N
    pos_b_norm        = pos_b / N
    pos_distance_norm = abs(pos_a - pos_b) / N

    # C. Move type
    move_type_id = float(move_type_map[move_type])

    # D. Parent context
    iteration        = int(sample_meta["iteration"])
    since_best       = float(iteration - last_best_iter)
    neighbor_id      = float(sample_meta.get("neighbor_id") or 0)

    # E. Window stats (clipped at array boundaries)
    W = window_radius

    def _win(pos: int) -> Tuple[float, float]:
        lo  = max(0, pos - W)
        hi  = min(N, pos + W + 1)
        win = radii_global[order[lo:hi]]
        return float(win.mean()), float(win.std())

    wm_a, ws_a = _win(pos_a)
    wm_b, ws_b = _win(pos_b)

    return {
        # 16 model input features
        "radius_a":             r_a,
        "radius_b":             r_b,
        "radius_diff":          radius_diff,
        "radius_ratio":         radius_ratio,
        "pos_a_norm":           pos_a_norm,
        "pos_b_norm":           pos_b_norm,
        "pos_distance_norm":    pos_distance_norm,
        "move_type_id":         move_type_id,
        "parent_porosity":      float(parent_porosity),
        "iteration":            float(iteration),
        "iterations_since_best": since_best,
        "neighbor_id":          neighbor_id,
        "window_mean_a":        wm_a,
        "window_std_a":         ws_a,
        "window_mean_b":        wm_b,
        "window_std_b":         ws_b,
        # Passthrough metadata — for labels / grouping only, NOT model inputs
        "sample_id":          int(sample_meta["sample_id"]),
        "move_type":          move_type,
        "porosity":           float(sample_meta["porosity"]),
        "placed_count":       int(sample_meta["placed_count"]),
        "skipped_count":      int(sample_meta["skipped_count"]),
        "n_stop":             int(sample_meta["n_stop"]),
        "total_circle_area":  float(sample_meta["total_circle_area"]),
        "runtime_sec":        float(sample_meta["runtime_sec"]),
        "is_best_so_far":     bool(sample_meta.get("is_best_so_far", False)),
    }
