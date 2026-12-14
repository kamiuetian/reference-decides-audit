from __future__ import annotations
from pathlib import Path
from typing import Dict, Tuple
import pandas as pd

def load_processed(processed_dir: str | Path):
    p = Path(processed_dir)
    users = pd.read_csv(p / "users.csv")
    items = pd.read_csv(p / "items.csv")
    inter = pd.read_csv(p / "interactions.csv")
    train = pd.read_csv(p / "splits/train.csv")
    val = pd.read_csv(p / "splits/val.csv")
    test = pd.read_csv(p / "splits/test.csv")
    return users, items, inter, train, val, test

def build_user_histories(inter_df: pd.DataFrame) -> Dict[int, list]:
    inter_df = inter_df.sort_values(["user_id", "timestamp"])
    hist: Dict[int, list] = {}
    for u, g in inter_df.groupby("user_id"):
        hist[int(u)] = [int(x) for x in g["item_id"].tolist()]
    return hist

def seen_items_from_train(train_df: pd.DataFrame) -> Dict[int, set]:
    train_df = train_df.sort_values(["user_id", "timestamp"])
    seen: Dict[int, set] = {}
    for u, g in train_df.groupby("user_id"):
        seen[int(u)] = set(int(x) for x in g["item_id"].tolist())
    return seen

def popularity_from_train(train_df: pd.DataFrame) -> pd.Series:
    pop = train_df.groupby("item_id").size().rename("count")
    return pop
