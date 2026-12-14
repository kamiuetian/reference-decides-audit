from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple
import pandas as pd

from rga.data.common import (
    SplitConfig,
    standardize_interactions,
    filter_min_interactions,
    remap_ids,
    temporal_split_user,
    temporal_split_global,
    write_processed,
    write_splits,
)


@dataclass
class MLConfig:
    raw_dir: Path
    processed_dir: Path
    ratings_file: str = "ratings.csv"
    movies_file: str = "movies.csv"
    tags_file: Optional[str] = "tags.csv"
    as_implicit: bool = True
    rating_threshold: float = 3.5
    min_user_interactions: int = 5
    min_item_interactions: int = 5
    # FIX: default_factory instead of SplitConfig()
    split: SplitConfig = field(default_factory=SplitConfig)


def load_ratings(cfg: MLConfig) -> pd.DataFrame:
    path = cfg.raw_dir / cfg.ratings_file
    df = pd.read_csv(path)
    return df


def load_movies(cfg: MLConfig) -> pd.DataFrame:
    path = cfg.raw_dir / cfg.movies_file
    df = pd.read_csv(path)
    return df


def preprocess(cfg: MLConfig):
    ratings = load_ratings(cfg)
    inter = standardize_interactions(
        ratings,
        user_col="userId",
        item_col="movieId",
        ts_col="timestamp",
        label_col=None,
    )

    # Preserve explicit rating signals even in the implicit setting so that
    # downstream RL can use shaped rewards instead of a constant 1.0 reward.
    rating = ratings["rating"].astype("float32")
    inter["rating"] = rating
    inter["rating_norm"] = ((rating - float(cfg.rating_threshold)) / max(1e-6, 5.0 - float(cfg.rating_threshold))).clip(0.0, 1.0)

    if cfg.as_implicit:
        inter["label"] = (rating >= cfg.rating_threshold).astype("int32")
    else:
        inter["label"] = (rating >= cfg.rating_threshold).astype("int32")

    inter = inter[inter["label"] == 1]
    inter = filter_min_interactions(inter, cfg.min_user_interactions, cfg.min_item_interactions)

    movies = load_movies(cfg)
    items = pd.DataFrame({
        "item_raw": movies["movieId"].astype("int64"),
        "title": movies.get("title", pd.Series([""] * len(movies))).astype("string"),
        "genres": movies.get("genres", pd.Series([""] * len(movies))).astype("string"),
    })

    inter_remap, maps = remap_ids(inter)
    user_map = pd.DataFrame({
        "user_raw": list(maps["user_map"].keys()),
        "user_id": list(maps["user_map"].values())
    })
    item_map = pd.DataFrame({
        "item_raw": list(maps["item_map"].keys()),
        "item_id": list(maps["item_map"].values())
    })

    users = user_map.sort_values("user_id").reset_index(drop=True)
    items = (
        items.merge(item_map, on="item_raw", how="inner")
        .sort_values("item_id")
        .reset_index(drop=True)
    )
    users["user_features"] = ""
    items["item_features"] = items["genres"]

    return (
        users[["user_id", "user_raw", "user_features"]],
        items[["item_id", "item_raw", "title", "item_features"]],
        inter_remap,
    )


def build_movielens(cfg: MLConfig) -> None:
    users, items, inter = preprocess(cfg)
    write_processed(users, items, inter, cfg.processed_dir)

    split_cfg = cfg.split
    split_cfg.min_user_interactions = cfg.min_user_interactions

    if split_cfg.per_user:
        train, val, test = temporal_split_user(inter, split_cfg)
    else:
        train, val, test = temporal_split_global(inter, split_cfg)

    write_splits(train, val, test, cfg.processed_dir)
