"""
Ranking metrics implemented from scratch.

NDCG@K uses the graded-relevance DCG/IDCG formula.
Hit@K and Top-K Regret operate on raw porosity values.
"""
from __future__ import annotations

import numpy as np


def dcg_at_k(relevances: np.ndarray, k: int) -> float:
    """DCG@K with graded relevance:  Σ (2^rel - 1) / log2(rank + 1)."""
    rel = np.asarray(relevances[:k], dtype=float)
    if len(rel) == 0:
        return 0.0
    gains     = 2.0 ** rel - 1.0
    discounts = np.log2(np.arange(2, len(rel) + 2))   # log2(2), log2(3), ...
    return float((gains / discounts).sum())


def ndcg_at_k(
    true_relevances: np.ndarray,
    pred_scores: np.ndarray,
    k: int,
) -> float:
    """
    NDCG@K.
    Predicted ranking = descending order of pred_scores.
    Ideal ranking     = descending order of true_relevances.
    """
    true_rel = np.asarray(true_relevances, dtype=float)
    pred_sc  = np.asarray(pred_scores,     dtype=float)

    pred_order  = np.argsort(-pred_sc)
    ideal_order = np.argsort(-true_rel)

    dcg  = dcg_at_k(true_rel[pred_order],  k)
    idcg = dcg_at_k(true_rel[ideal_order], k)

    return dcg / idcg if idcg > 0.0 else 0.0


def hit_at_k(
    true_porosities: np.ndarray,
    pred_scores: np.ndarray,
    k: int,
) -> float:
    """1 if the true-best candidate appears in the top-K by predicted score."""
    true_por = np.asarray(true_porosities, dtype=float)
    pred_sc  = np.asarray(pred_scores,     dtype=float)

    best_idx = int(np.argmax(true_por))
    topk_set = set(np.argsort(-pred_sc)[:k].tolist())
    return 1.0 if best_idx in topk_set else 0.0


def topk_regret(
    true_porosities: np.ndarray,
    pred_scores: np.ndarray,
    k: int,
) -> float:
    """max(true_porosity) - max(true_porosity among top-K by model score)."""
    true_por = np.asarray(true_porosities, dtype=float)
    pred_sc  = np.asarray(pred_scores,     dtype=float)

    max_true = float(true_por.max())
    topk_idx = np.argsort(-pred_sc)[:k]
    max_topk = float(true_por[topk_idx].max())
    return max_true - max_topk


def random_topk_regret(
    true_porosities: np.ndarray,
    k: int,
    n_draws: int = 100,
    rng: np.random.Generator = None,
) -> float:
    """Average top-K regret over n_draws uniformly random subsets of size k."""
    if rng is None:
        rng = np.random.default_rng(42)
    true_por = np.asarray(true_porosities, dtype=float)
    n = len(true_por)
    if n <= k:
        return 0.0
    max_true = float(true_por.max())
    regrets = [
        max_true - float(true_por[rng.choice(n, size=k, replace=False)].max())
        for _ in range(n_draws)
    ]
    return float(np.mean(regrets))
