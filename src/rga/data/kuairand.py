# KUAIRAND_RQ23_V1: KuaiRand data adapter for RQ2/RQ3 sparse-reward + semantic/RL experiments.
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Optional
import os

import numpy as np
import pandas as pd

from rga.data.common import (
    SplitConfig,
    filter_min_interactions,
    remap_ids,
    temporal_split_user,
    temporal_split_global,
    write_processed,
    write_splits,
)


@dataclass
class KuaiRandSchemaMap:
    """Backward-compatible placeholder for the generic data_build schema interface.

KuaiRand uses fixed official column names in this adapter; the schema map is
kept so older imports/notebooks continue to work.
    """
    user_id: str = "user_id"
    item_id: str = "video_id"
    ts_ms: str = "time_ms"
    click: str = "is_click"
    like: str = "is_like"
    follow: str = "is_follow"
    dwell: str = "play_time_ms"


@dataclass
class KuaiRandConfig:
    """Preprocessing config for KuaiRand-Pure / 1K / 27K.

    Supports both normalized files (``user_behavior.csv``, ``user_features.csv``,
    ``item_features.csv``) and the original KuaiRand files (``log_*``,
    ``user_features_*``, ``video_features_basic_*``). Environment variables used
    by the Kaggle notebook can cap rows/items for smoke tests without changing
    code:

    - RGA_KUAIRAND_LOG_MODE: all | random | standard | recent_standard
    - RGA_KUAIRAND_MAX_INTERACTIONS: integer cap, 0/empty = no cap
    - RGA_KUAIRAND_MAX_ITEMS: keep most frequent items, 0/empty = no cap
    """

    raw_dir: Path
    processed_dir: Path
    interactions_file: str = "auto"
    users_file: str = "auto"
    items_file: str = "auto"
    min_user_interactions: int = 5
    min_item_interactions: int = 5
    split: SplitConfig = field(default_factory=SplitConfig)
    log_mode: str = "all"
    prefer_random_logs: bool = False
    max_interactions: Optional[int] = None
    max_items: Optional[int] = None
    seed: int = 42


def _env_int(name: str, default: Optional[int] = None) -> Optional[int]:
    val = os.environ.get(name, "")
    if not val:
        return default
    try:
        return int(val)
    except Exception:
        return default


def _find_files(raw_dir: Path, patterns: Iterable[str]) -> List[Path]:
    found: List[Path] = []
    for pat in patterns:
        found.extend(sorted(raw_dir.rglob(pat)))
    seen = set()
    out = []
    for p in found:
        try:
            rp = p.resolve()
        except Exception:
            rp = p
        if rp not in seen:
            seen.add(rp)
            out.append(p)
    return out


def _read_csv_limited(path: Path, usecols: Optional[List[str]] = None, nrows: Optional[int] = None) -> pd.DataFrame:
    try:
        return pd.read_csv(path, usecols=usecols, nrows=nrows, low_memory=False)
    except ValueError:
        head = pd.read_csv(path, nrows=1)
        cols = [c for c in (usecols or []) if c in head.columns]
        return pd.read_csv(path, usecols=cols or None, nrows=nrows, low_memory=False)


def _select_log_files(cfg: KuaiRandConfig) -> List[Path]:
    raw_dir = cfg.raw_dir
    if cfg.interactions_file and cfg.interactions_file != "auto":
        p = raw_dir / cfg.interactions_file
        if not p.exists():
            raise FileNotFoundError(f"KuaiRand interactions file not found: {p}")
        return [p]

    files = _find_files(raw_dir, ["user_behavior.csv", "log_random*.csv", "log_standard*.csv"])
    if not files:
        for p in _find_files(raw_dir, ["*.csv"]):
            try:
                cols = set(pd.read_csv(p, nrows=1).columns)
            except Exception:
                continue
            if {"user_id", "video_id"}.issubset(cols) and ("time_ms" in cols or "timestamp" in cols):
                files.append(p)
    if not files:
        raise FileNotFoundError(f"No KuaiRand log files found under {raw_dir}")

    mode = str(os.environ.get("RGA_KUAIRAND_LOG_MODE", cfg.log_mode or "all")).lower()
    if cfg.prefer_random_logs:
        mode = "random"
    if mode == "random":
        files = [p for p in files if "random" in p.name.lower()]
    elif mode == "standard":
        files = [p for p in files if "standard" in p.name.lower()]
    elif mode in {"standard_recent", "recent_standard"}:
        files = [p for p in files if "standard_4_22" in p.name.lower() or "standard_recent" in p.name.lower()]
    if not files:
        raise FileNotFoundError(f"No KuaiRand log files remained after log_mode={mode}")

    def key(p: Path):
        n = p.name.lower()
        return (0 if n == "user_behavior.csv" else 1 if "random" in n else 2 if "4_22" in n else 3, n)
    return sorted(files, key=key)


def _timestamp_from_log(df: pd.DataFrame) -> pd.Series:
    if "timestamp" in df.columns:
        s = pd.to_numeric(df["timestamp"], errors="coerce").fillna(0).astype("int64")
        return (s // 1000).where(s > 10_000_000_000, s).astype("int64")
    if "time_ms" in df.columns:
        return (pd.to_numeric(df["time_ms"], errors="coerce").fillna(0).astype("int64") // 1000).astype("int64")
    if "date" in df.columns and "hourmin" in df.columns:
        d = df["date"].astype(str).str.replace(r"\D", "", regex=True).str.zfill(8)
        hm = df["hourmin"].astype(str).str.replace(r"\D", "", regex=True).str.zfill(4)
        ts = pd.to_datetime(d + hm, format="%Y%m%d%H%M", errors="coerce")
        return (ts.astype("int64") // 10**9).fillna(0).astype("int64")
    return pd.Series(np.arange(len(df)), index=df.index, dtype="int64")


def _binary(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(np.zeros(len(df), dtype=np.float32), index=df.index)
    return (pd.to_numeric(df[col], errors="coerce").fillna(0) > 0).astype("float32")


def _load_interactions(cfg: KuaiRandConfig) -> pd.DataFrame:
    files = _select_log_files(cfg)
    max_inter = _env_int("RGA_KUAIRAND_MAX_INTERACTIONS", cfg.max_interactions)
    per_file_nrows = None
    if max_inter and max_inter > 0:
        per_file_nrows = max(1, int(np.ceil(max_inter / max(1, len(files)))))

    usecols = [
        "user_id", "video_id", "item_id", "date", "hourmin", "time_ms", "timestamp",
        "is_click", "is_like", "is_follow", "is_comment", "is_forward", "is_hate",
        "long_view", "play_time_ms", "duration_ms", "profile_stay_time",
        "comment_stay_time", "is_profile_enter", "is_rand", "tab",
    ]
    frames: List[pd.DataFrame] = []
    for p in files:
        print(f"[KuaiRand] reading log {p.name}")
        df = _read_csv_limited(p, usecols=usecols, nrows=per_file_nrows)
        if "video_id" not in df.columns and "item_id" in df.columns:
            df = df.rename(columns={"item_id": "video_id"})
        if not {"user_id", "video_id"}.issubset(df.columns):
            continue
        df["_source_file"] = p.name
        frames.append(df)
    if not frames:
        raise FileNotFoundError("No usable KuaiRand interaction rows found.")
    raw = pd.concat(frames, ignore_index=True)
    if max_inter and max_inter > 0 and len(raw) > max_inter:
        sort_cols = [c for c in ["user_id", "time_ms", "timestamp"] if c in raw.columns]
        raw = raw.sample(n=max_inter, random_state=int(cfg.seed)).sort_values(sort_cols or ["user_id"]).reset_index(drop=True)
    print(f"[KuaiRand] loaded {len(raw):,} raw interaction rows from {len(frames)} file(s)")
    return raw


def _feature_string(row: pd.Series, skip: set[str], max_parts: int = 80) -> str:
    parts = []
    for c, v in row.items():
        if c in skip:
            continue
        if pd.isna(v):
            continue
        sv = str(v).strip()
        if not sv or sv.lower() in {"nan", "none", "null", "[]", "{}"}:
            continue
        parts.append(f"{c}={sv}")
        if len(parts) >= max_parts:
            break
    return "|".join(parts)


def _find_user_features(cfg: KuaiRandConfig) -> Optional[Path]:
    if cfg.users_file and cfg.users_file != "auto":
        p = cfg.raw_dir / cfg.users_file
        return p if p.exists() else None
    files = _find_files(cfg.raw_dir, ["user_features*.csv", "users.csv"])
    return files[0] if files else None


def _find_item_features(cfg: KuaiRandConfig) -> Optional[Path]:
    if cfg.items_file and cfg.items_file != "auto":
        p = cfg.raw_dir / cfg.items_file
        return p if p.exists() else None
    files = _find_files(cfg.raw_dir, ["item_features.csv", "video_features_basic*.csv", "kuairand_video_categories.csv"])
    normalized = [p for p in files if p.name.lower() == "item_features.csv"]
    basic = [p for p in files if "video_features_basic" in p.name.lower()]
    cats = [p for p in files if "categories" in p.name.lower()]
    return (normalized or basic or cats or files or [None])[0]


def _merge_optional_video_semantics(items: pd.DataFrame, raw_dir: Path) -> pd.DataFrame:
    out = items.copy()
    for pat in ["kuairand_video_categories.csv", "*video_categories*.csv", "kuairand_video_captions.csv", "*video_captions*.csv"]:
        for p in _find_files(raw_dir, [pat]):
            try:
                extra = pd.read_csv(p, low_memory=False)
            except Exception:
                continue
            id_col = "video_id" if "video_id" in extra.columns else "item_id" if "item_id" in extra.columns else None
            if id_col is None:
                continue
            extra = extra.rename(columns={id_col: "video_id"})
            keep = [c for c in extra.columns if c != "video_id"][:20]
            out = out.merge(extra[["video_id"] + keep].drop_duplicates("video_id"), on="video_id", how="left")
    return out


def _read_item_features(path: Path) -> pd.DataFrame:
    try:
        head_cols = list(pd.read_csv(path, nrows=1).columns)
        preferred_cols = {
            "video_id", "item_id", "author_id", "video_type", "upload_dt", "upload_type",
            "visible_status", "video_duration", "music_id", "music_type", "tag",
            "category", "categories", "caption", "title", "manual_keyword_list", "machine_keyword_list",
        }
        usecols = [c for c in head_cols if c in preferred_cols or c.startswith("feat") or c.startswith("onehot")]
        return pd.read_csv(path, usecols=usecols or None, low_memory=False)
    except Exception:
        return pd.read_csv(path, low_memory=False)


def preprocess(cfg: KuaiRandConfig):
    raw = _load_interactions(cfg).copy()
    raw["timestamp"] = _timestamp_from_log(raw)

    inter = pd.DataFrame({
        "user_raw": pd.to_numeric(raw["user_id"], errors="coerce").fillna(-1).astype("int64"),
        "item_raw": pd.to_numeric(raw["video_id"], errors="coerce").fillna(-1).astype("int64"),
        "timestamp": pd.to_numeric(raw["timestamp"], errors="coerce").fillna(0).astype("int64"),
    })
    valid_mask = (inter["user_raw"] >= 0) & (inter["item_raw"] >= 0)
    raw = raw.loc[valid_mask].reset_index(drop=True)
    inter = inter.loc[valid_mask].reset_index(drop=True)

    inter["click"] = _binary(raw, "is_click")
    inter["like"] = _binary(raw, "is_like")
    inter["follow"] = _binary(raw, "is_follow")
    inter["comment"] = _binary(raw, "is_comment")
    inter["forward"] = _binary(raw, "is_forward")
    inter["hate"] = _binary(raw, "is_hate")
    inter["long_view"] = _binary(raw, "long_view")
    inter["profile_enter"] = _binary(raw, "is_profile_enter")
    if "is_rand" in raw.columns:
        inter["is_rand"] = _binary(raw, "is_rand")
    if "tab" in raw.columns:
        inter["tab"] = pd.to_numeric(raw["tab"], errors="coerce").fillna(-1).astype("int16")

    play = pd.to_numeric(raw.get("play_time_ms", pd.Series(np.zeros(len(raw)))), errors="coerce").fillna(0).astype("float32")
    dur = pd.to_numeric(raw.get("duration_ms", pd.Series(np.zeros(len(raw)))), errors="coerce").fillna(0).astype("float32")
    inter["play_time"] = play
    inter["duration"] = dur
    q95 = float(np.nanpercentile(play, 95)) if len(play) else 1.0
    q95 = max(q95, 1.0)
    ratio = np.divide(play, np.maximum(dur, 1.0))
    inter["play_time_norm"] = np.clip(0.5 * (play / q95) + 0.5 * ratio, 0.0, 1.0).astype("float32")

    positive = (
        (inter["click"] > 0) |
        (inter["long_view"] > 0) |
        (inter["like"] > 0) |
        (inter["follow"] > 0) |
        (inter["comment"] > 0) |
        (inter["forward"] > 0) |
        (inter["profile_enter"] > 0)
    ) & ~(inter["hate"] > 0)
    inter["label"] = positive.astype("int32")
    inter = inter[inter["label"] == 1].copy()

    max_items = cfg.max_items or _env_int("RGA_KUAIRAND_MAX_ITEMS", None)
    if max_items and max_items > 0 and inter["item_raw"].nunique() > max_items:
        keep_items = inter.groupby("item_raw").size().sort_values(ascending=False).head(max_items).index
        inter = inter[inter["item_raw"].isin(keep_items)].copy()
        print(f"[KuaiRand] capped to top {max_items:,} items; interactions={len(inter):,}")

    inter = filter_min_interactions(inter, cfg.min_user_interactions, cfg.min_item_interactions)
    print(f"[KuaiRand] after positive/min filters: users={inter.user_raw.nunique():,}, items={inter.item_raw.nunique():,}, interactions={len(inter):,}")

    inter_remap, maps = remap_ids(inter)
    user_map = pd.DataFrame({"user_raw": list(maps["user_map"].keys()), "user_id": list(maps["user_map"].values())})
    item_map = pd.DataFrame({"item_raw": list(maps["item_map"].keys()), "item_id": list(maps["item_map"].values())})

    user_path = _find_user_features(cfg)
    if user_path and user_path.exists():
        u_df = pd.read_csv(user_path, low_memory=False)
        if "user_id" in u_df.columns:
            u_df = u_df.rename(columns={"user_id": "user_raw"})
            users = u_df.merge(user_map, on="user_raw", how="inner")
            users["user_features"] = users.apply(lambda r: _feature_string(r, {"user_id", "user_raw"}, max_parts=40), axis=1)
        else:
            users = user_map.copy()
            users["user_features"] = ""
    else:
        users = user_map.copy()
        users["user_features"] = ""
    users = users[["user_id", "user_raw", "user_features"]].sort_values("user_id").reset_index(drop=True)

    item_path = _find_item_features(cfg)
    if item_path and item_path.exists():
        i_df = _read_item_features(item_path)
        id_col = "video_id" if "video_id" in i_df.columns else "item_id" if "item_id" in i_df.columns else None
        if id_col is not None:
            i_df = i_df.rename(columns={id_col: "video_id"})
            i_df = _merge_optional_video_semantics(i_df, cfg.raw_dir)
            items = i_df.merge(item_map.rename(columns={"item_raw": "video_id"}), on="video_id", how="inner")
            if "caption" in items.columns:
                items["title"] = items["caption"].fillna("").astype(str)
            elif "title" in items.columns:
                items["title"] = items["title"].fillna("").astype(str)
            else:
                items["title"] = "video_" + items["video_id"].astype(str)
            if "tag" in items.columns and "tags" not in items.columns:
                items["tags"] = items["tag"].astype(str)
            elif "category" in items.columns and "tags" not in items.columns:
                items["tags"] = items["category"].astype(str)
            elif "categories" in items.columns and "tags" not in items.columns:
                items["tags"] = items["categories"].astype(str)
            elif "tags" not in items.columns:
                items["tags"] = ""
            items["item_features"] = items.apply(lambda r: _feature_string(r, {"item_id", "item_raw", "video_id", "title"}), axis=1)
            items = items.rename(columns={"video_id": "item_raw"})
        else:
            items = item_map.copy()
            items["title"] = "video_" + items["item_raw"].astype(str)
            items["tags"] = ""
            items["item_features"] = ""
    else:
        items = item_map.copy()
        items["title"] = "video_" + items["item_raw"].astype(str)
        items["tags"] = ""
        items["item_features"] = ""

    for c in ["item_id", "item_raw", "title", "tags", "item_features"]:
        if c not in items.columns:
            items[c] = "" if c not in {"item_id", "item_raw"} else -1
    items = items[["item_id", "item_raw", "title", "tags", "item_features"]].sort_values("item_id").reset_index(drop=True)

    return users, items, inter_remap


def build_kuairand(cfg: KuaiRandConfig) -> None:
    users, items, inter = preprocess(cfg)
    write_processed(users, items, inter, cfg.processed_dir)

    split_cfg = cfg.split
    split_cfg.min_user_interactions = cfg.min_user_interactions
    if split_cfg.per_user:
        train, val, test = temporal_split_user(inter, split_cfg)
    else:
        train, val, test = temporal_split_global(inter, split_cfg)
    write_splits(train, val, test, cfg.processed_dir)
