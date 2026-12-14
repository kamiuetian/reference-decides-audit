# FINALIZE_KUAIREC_V6: resume-safe KuaiRec finalization utilities.
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple
import pandas as pd
import numpy as np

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
class SchemaMap:
    user_id: str = "user_id"
    item_id: str = "item_id"
    ts: str = "timestamp"
    click: Optional[str] = "click"
    like: Optional[str] = "like"
    follow: Optional[str] = "follow"
    dwell: Optional[str] = "play_time"


@dataclass
class KuaiConfig:
    raw_dir: Path
    processed_dir: Path
    interactions_file: str = "user_behavior.csv"
    users_file: Optional[str] = "user_features.csv"
    items_file: Optional[str] = "item_features.csv"

    # FIX 1: use default_factory for SchemaMap
    schema: SchemaMap = field(default_factory=SchemaMap)

    min_user_interactions: int = 5
    min_item_interactions: int = 5

    # FIX 2: use default_factory for SplitConfig
    split: SplitConfig = field(default_factory=SplitConfig)


def load_interactions(cfg: KuaiConfig) -> pd.DataFrame:
    return pd.read_csv(cfg.raw_dir / cfg.interactions_file)


def load_users(cfg: KuaiConfig) -> Optional[pd.DataFrame]:
    if cfg.users_file:
        p = cfg.raw_dir / cfg.users_file
        if p.exists():
            return pd.read_csv(p)
    return None


def load_items(cfg: KuaiConfig) -> Optional[pd.DataFrame]:
    if cfg.items_file:
        p = cfg.raw_dir / cfg.items_file
        if p.exists():
            return pd.read_csv(p)
    return None


def preprocess(cfg: KuaiConfig):
    raw = load_interactions(cfg)
    s = cfg.schema
    inter = standardize_interactions(raw, s.user_id, s.item_id, s.ts, label_col=None)

    # implicit label: click/like/follow > 0
    signals = []
    for col in [s.click, s.like, s.follow]:
        if col and col in raw.columns:
            signals.append((raw[col] > 0).astype(np.int32))

    if signals:
        imp = np.clip(np.sum(signals, axis=0), 0, 1).astype(np.int32)
        inter["label"] = imp
    else:
        inter["label"] = 1

    # Preserve auxiliary engagement signals for reward shaping.
    if s.click and s.click in raw.columns:
        inter["click"] = raw[s.click].fillna(0).astype("float32")
    if s.like and s.like in raw.columns:
        inter["like"] = raw[s.like].fillna(0).astype("float32")
    if s.follow and s.follow in raw.columns:
        inter["follow"] = raw[s.follow].fillna(0).astype("float32")
    if s.dwell and s.dwell in raw.columns:
        dwell = raw[s.dwell].fillna(0).astype("float32")
        inter["play_time"] = dwell
        q95 = float(np.nanpercentile(dwell, 95)) if len(dwell) else 1.0
        q95 = max(q95, 1.0)
        inter["play_time_norm"] = np.clip(dwell / q95, 0.0, 1.0).astype("float32")

    inter = inter[inter["label"] == 1]
    inter = filter_min_interactions(inter, cfg.min_user_interactions, cfg.min_item_interactions)

    # users
    u_df = load_users(cfg)
    if u_df is not None and s.user_id in u_df.columns:
        users = pd.DataFrame({"user_raw": u_df[s.user_id].astype("int64")})
        users["user_features"] = ""
    else:
        users = pd.DataFrame({"user_raw": inter["user_raw"].unique()})
        users["user_features"] = ""

    # items
    i_df = load_items(cfg)
    if i_df is not None and s.item_id in i_df.columns:
        items = pd.DataFrame({"item_raw": i_df[s.item_id].astype("int64")})
        items["title"] = i_df.get("title", "")
        # FINALIZE_KUAIREC_V5: preserve item metadata for semantic/category diversity.
        skip_cols = {s.item_id, "item_id", "video_id", "title"}
        feature_cols = [c for c in i_df.columns if c not in skip_cols]
        def _feature_string(row):
            vals = []
            for c in feature_cols:
                v = row.get(c, "")
                if pd.isna(v):
                    continue
                sv = str(v).strip()
                if sv and sv.lower() not in {"nan", "none", "null", "[]", "{}"}:
                    vals.append(f"{c}={sv}")
            return "|".join(vals[:80])
        items["item_features"] = i_df.apply(_feature_string, axis=1) if feature_cols else ""
    else:
        items = pd.DataFrame({"item_raw": inter["item_raw"].unique()})
        items["title"] = ""
        items["item_features"] = ""

    inter_remap, maps = remap_ids(inter)
    user_map = pd.DataFrame({"user_raw": maps["user_map"].keys(),
                             "user_id": maps["user_map"].values()})
    item_map = pd.DataFrame({"item_raw": maps["item_map"].keys(),
                             "item_id": maps["item_map"].values()})

    users = users.merge(user_map, on="user_raw").sort_values("user_id").reset_index(drop=True)
    items = items.merge(item_map, on="item_raw").sort_values("item_id").reset_index(drop=True)

    return (
        users[["user_id", "user_raw", "user_features"]],
        items[["item_id", "item_raw", "title", "item_features"]],
        inter_remap,
    )


def build_kuairec(cfg: KuaiConfig) -> None:
    users, items, inter = preprocess(cfg)
    write_processed(users, items, inter, cfg.processed_dir)

    split_cfg = cfg.split
    split_cfg.min_user_interactions = cfg.min_user_interactions
    if split_cfg.per_user:
        train, val, test = temporal_split_user(inter, split_cfg)
    else:
        train, val, test = temporal_split_global(inter, split_cfg)

    write_splits(train, val, test, cfg.processed_dir)
