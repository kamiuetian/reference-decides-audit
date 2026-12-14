from __future__ import annotations

from typing import Dict, Iterable, Set

import numpy as np
import pandas as pd


_ENGAGEMENT_COLUMNS = (
    "click", "like", "follow", "comment", "forward", "long_view", "profile_enter"
)


def _user_mean(df: pd.DataFrame, values: pd.Series) -> Dict[int, float]:
    if df.empty or "user_id" not in df.columns:
        return {}
    work = pd.DataFrame({"user_id": df["user_id"].astype(int), "value": values.astype(float)})
    return {int(k): float(v) for k, v in work.groupby("user_id")["value"].mean().to_dict().items()}


def build_user_strata_features(
    train: pd.DataFrame,
    positives: Dict[int, Set[int]],
    popularity: Dict[int, int],
) -> Dict[int, Dict[str, float]]:
    """Create prespecifiable user features using training/held-out truth only.

    Recommendation outputs are intentionally excluded so these variables can be
    used for subgroup definitions without conditioning on the evaluated method.
    """
    features: Dict[int, Dict[str, float]] = {}
    if not train.empty and "user_id" in train.columns:
        histories = train.groupby("user_id").size().to_dict()
        unique_histories = train.groupby("user_id")["item_id"].nunique().to_dict()
        for user_id in set(histories) | set(unique_histories):
            features.setdefault(int(user_id), {})["train_history_len"] = float(histories.get(user_id, 0))
            features[int(user_id)]["train_unique_item_count"] = float(unique_histories.get(user_id, 0))

        if "label" in train.columns and pd.to_numeric(train["label"], errors="coerce").nunique(dropna=True) > 1:
            label = pd.to_numeric(train["label"], errors="coerce").fillna(0.0).clip(0.0, 1.0)
            for user_id, value in _user_mean(train, label).items():
                features.setdefault(user_id, {})["train_positive_event_rate"] = value

        present_engagement = [c for c in _ENGAGEMENT_COLUMNS if c in train.columns]
        if present_engagement:
            engagement = train[present_engagement].apply(pd.to_numeric, errors="coerce").fillna(0.0).clip(lower=0.0)
            signal_count = (engagement > 0.0).sum(axis=1).astype(float)
            for user_id, value in _user_mean(train, signal_count).items():
                features.setdefault(user_id, {})["train_mean_engagement_signals"] = value
        if "long_view" in train.columns:
            long_view = (pd.to_numeric(train["long_view"], errors="coerce").fillna(0.0) > 0.0).astype(float)
            for user_id, value in _user_mean(train, long_view).items():
                features.setdefault(user_id, {})["train_long_view_rate"] = value

    nonzero_pop = np.asarray([float(v) for v in popularity.values() if float(v) > 0.0], dtype=float)
    tail_cut = float(np.quantile(nonzero_pop, 0.25)) if len(nonzero_pop) else 0.0
    head_cut = float(np.quantile(nonzero_pop, 0.75)) if len(nonzero_pop) else 0.0
    for user_id, item_ids in positives.items():
        pops = np.asarray([float(popularity.get(int(item_id), 0)) for item_id in item_ids], dtype=float)
        record = features.setdefault(int(user_id), {})
        record["heldout_positive_count"] = float(len(pops))
        record["heldout_mean_item_popularity"] = float(np.mean(pops)) if len(pops) else float("nan")
        record["heldout_tail_share"] = float(np.mean(pops <= tail_cut)) if len(pops) else float("nan")
        record["heldout_head_share"] = float(np.mean(pops >= head_cut)) if len(pops) else float("nan")
    return features


def add_user_strata_columns(df: pd.DataFrame, features: Dict[int, Dict[str, float]]) -> pd.DataFrame:
    out = df.copy()
    keys = sorted({key for record in features.values() for key in record})
    for key in keys:
        out[key] = out["user_id"].map(lambda user_id: features.get(int(user_id), {}).get(key, np.nan))
    return out
