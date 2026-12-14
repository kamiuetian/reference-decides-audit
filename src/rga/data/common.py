from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple
import pandas as pd
import numpy as np

@dataclass
class SplitConfig:
    val_ratio: float = 0.1
    test_ratio: float = 0.1
    per_user: bool = True
    min_user_interactions: int = 5

def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)

def to_int_id(series: pd.Series) -> Tuple[pd.Series, Dict[int, int]]:
    # Robust mapping to contiguous ints [0..n-1] preserving first-appearance order.
    codes, uniques = pd.factorize(series.astype("int64"), sort=False)
    mapping = {int(u): int(i) for i, u in enumerate(uniques)}
    return pd.Series(codes, index=series.index, dtype="int64"), mapping

def standardize_interactions(df: pd.DataFrame,
                             user_col: str,
                             item_col: str,
                             ts_col: str,
                             label_col: str | None = None) -> pd.DataFrame:
    ts = pd.to_datetime(df[ts_col], unit="s", errors="coerce")
    out = pd.DataFrame({
        "user_raw": df[user_col].astype("int64"),
        "item_raw": df[item_col].astype("int64"),
        "timestamp": (ts.view("int64") // 10**9).astype("int64"),
    })
    if label_col is not None and label_col in df.columns:
        out["label"] = df[label_col].astype("int32")
    else:
        out["label"] = 1
    return out

def filter_min_interactions(df: pd.DataFrame,
                            min_user: int = 1,
                            min_item: int = 1) -> pd.DataFrame:
    if min_user > 1:
        ucnt = df.groupby("user_raw").size()
        keep_u = ucnt[ucnt >= min_user].index
        df = df[df["user_raw"].isin(keep_u)]
    if min_item > 1:
        icnt = df.groupby("item_raw").size()
        keep_i = icnt[icnt >= min_item].index
        df = df[df["item_raw"].isin(keep_i)]
    return df

def remap_ids(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Dict[int, int]]]:
    """Remap raw ids to contiguous ids while preserving auxiliary interaction columns.

    Older versions of the pipeline dropped every column except
    ``user_id``, ``item_id``, ``timestamp`` and ``label``. That made it
    impossible to do reward shaping later because rating / dwell / like
    signals were silently discarded during preprocessing.
    """
    u_codes, u_map = to_int_id(df["user_raw"])
    i_codes, i_map = to_int_id(df["item_raw"])
    df = df.copy()
    df["user_id"] = u_codes
    df["item_id"] = i_codes

    base_cols = ["user_id", "item_id", "timestamp", "label"]
    extra_cols = [
        c for c in df.columns
        if c not in {"user_raw", "item_raw", "user_id", "item_id", "timestamp", "label"}
    ]
    return df[base_cols + extra_cols], {"user_map": u_map, "item_map": i_map}

def temporal_split_user(df: pd.DataFrame, cfg: SplitConfig) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # Per-user temporal split with guard for low-activity users.
    parts: List[pd.DataFrame] = []
    for u, g in df.sort_values("timestamp").groupby("user_id"):
        n = len(g)
        if n < max(3, cfg.min_user_interactions):
            parts.append(g.assign(split="train"))
            continue
        n_val = int(np.floor(n * cfg.val_ratio))
        n_test = int(np.floor(n * cfg.test_ratio))
        n_train = max(1, n - n_val - n_test)
        idx = g.index
        split = np.array(["train"] * n, dtype=object)
        # compute segment boundaries
        val_start = n_train
        val_end = n_train + n_val
        test_start = n - n_test
        if n_val > 0:
            split[val_start:val_end] = "val"
        if n_test > 0:
            split[test_start:] = "test"
        parts.append(g.assign(split=split))
    full = pd.concat(parts, ignore_index=True)
    return full[full["split"] == "train"], full[full["split"] == "val"], full[full["split"] == "test"]

def temporal_split_global(df: pd.DataFrame, cfg: SplitConfig) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = df.sort_values("timestamp")
    n = len(df)
    n_test = int(np.floor(n * cfg.test_ratio))
    n_val = int(np.floor(n * cfg.val_ratio))
    n_train = max(1, n - n_val - n_test)
    train = df.iloc[:n_train]
    val = df.iloc[n_train:n_train+n_val]
    test = df.iloc[n_train+n_val:]
    return train, val, test

def save_table(df: pd.DataFrame, base: Path) -> None:
    # Write CSV always; try Parquet if engine available
    base.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(base.with_suffix(".csv"), index=False)
    try:
        df.to_parquet(base.with_suffix(".parquet"))  # requires pyarrow or fastparquet
    except Exception:
        pass

def write_processed(users: pd.DataFrame,
                    items: pd.DataFrame,
                    inter: pd.DataFrame,
                    processed_dir: Path) -> None:
    ensure_dir(processed_dir)
    save_table(users, processed_dir / "users")
    save_table(items, processed_dir / "items")
    save_table(inter, processed_dir / "interactions")

def write_splits(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame, processed_dir: Path) -> None:
    split_dir = processed_dir / "splits"
    ensure_dir(split_dir)
    save_table(train, split_dir / "train")
    save_table(val, split_dir / "val")
    save_table(test, split_dir / "test")
