"""
Ranking group construction for XGBoost Ranker.

Group key:  (iteration, round(parent_porosity, 6))
Relevance:  graded 0 .. N_RELEVANCE_BINS-1 by porosity rank within group
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def build_ranking_groups(
    df: pd.DataFrame,
    min_group_size: int = 3,
    n_bins: int = 5,
) -> pd.DataFrame:
    """
    Parameters
    ----------
    df              DataFrame with at least: iteration, parent_porosity,
                    sample_id, porosity columns.
    min_group_size  Drop groups smaller than this.
    n_bins          Number of relevance levels (labels 0 .. n_bins-1).

    Returns
    -------
    DataFrame with new columns: group_id (int), relevance (int 0..n_bins-1).
    Sorted by [group_id, sample_id] — mandatory for xgb.DMatrix.set_group().
    """
    df = df.copy()

    # --- Group key ---
    df["_group_key"] = list(zip(
        df["iteration"].astype(int),
        df["parent_porosity"].round(6),
    ))

    # --- Integer group IDs ---
    key_to_id = {k: i for i, k in enumerate(sorted(set(df["_group_key"])))}
    df["group_id"] = df["_group_key"].map(key_to_id)
    df.drop(columns=["_group_key"], inplace=True)

    # --- Drop small groups ---
    sizes = df.groupby("group_id")["group_id"].transform("count")
    df = df[sizes >= min_group_size].copy()

    # --- Re-assign dense group IDs after dropping ---
    surviving = sorted(df["group_id"].unique())
    remap = {old: new for new, old in enumerate(surviving)}
    df["group_id"] = df["group_id"].map(remap)

    # --- Graded relevance labels (0 .. n_bins-1) ---
    def _label(grp: pd.DataFrame) -> pd.Series:
        n = len(grp)
        if n == 1:
            return pd.Series([0], index=grp.index)
        # Rank ascending: lowest porosity → rank 1, highest → rank n
        ranks = grp["porosity"].rank(method="average", ascending=True)
        # Map [1, n] → [0, n_bins-1] linearly
        labels = ((ranks - 1) / (n - 1) * (n_bins - 1)).round().astype(int)
        return labels.clip(0, n_bins - 1)

    df["relevance"] = (
        df.groupby("group_id", group_keys=False)
          .apply(_label)
    )

    # --- Sort: required for xgb.DMatrix.set_group() ---
    df = df.sort_values(["group_id", "sample_id"]).reset_index(drop=True)

    return df
