from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Dict
import numpy as np
import pandas as pd

from .common import save_table

@dataclass
class NegSampleCfg:
    negatives_per_pos: int = 50
    seed: int = 42

def _build_user_pos_set(df: pd.DataFrame) -> Dict[int, set]:
    user_pos: Dict[int, set] = {}
    for u, g in df.groupby("user_id"):
        user_pos[int(u)] = set(int(i) for i in g["item_id"].tolist())
    return user_pos

def sample_pairs(split_df: pd.DataFrame, n_items: int, cfg: NegSampleCfg) -> pd.DataFrame:
    rng = np.random.default_rng(cfg.seed)
    user_pos = _build_user_pos_set(split_df)
    rows = []
    for u, g in split_df.groupby("user_id"):
        pos_items = list(set(int(i) for i in g["item_id"].tolist()))
        # positives
        for i in pos_items:
            rows.append((int(u), i, 1))
        # negatives
        exclude = set(pos_items)
        need = cfg.negatives_per_pos * max(1, len(pos_items))
        cand = []
        while len(cand) < need:
            samp = rng.integers(0, n_items, size=need*2)
            for x in samp:
                if int(x) not in exclude:
                    cand.append(int(x))
                    if len(cand) >= need:
                        break
        for i in cand[:need]:
            rows.append((int(u), i, 0))
    out = pd.DataFrame(rows, columns=["user_id", "item_id", "label"])
    return out

def write_eval_pairs(processed_dir: Path, val_pairs: pd.DataFrame | None, test_pairs: pd.DataFrame | None) -> None:
    eval_dir = processed_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    if val_pairs is not None:
        save_table(val_pairs, eval_dir / "val_pairs")
    if test_pairs is not None:
        save_table(test_pairs, eval_dir / "test_pairs")
