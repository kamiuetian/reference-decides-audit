"""Transparent category-overlap reference (EXPERIMENT_PLAN_cat_reference.md). Pure functions."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

_FEAT = re.compile(r"feat=\[([^\]]*)\]")


def parse_categories(s) -> list:
    m = _FEAT.search(str(s) if s is not None else "")
    if not m:
        return []
    return sorted({int(x) for x in re.findall(r"-?\d+", m.group(1))})


def make_category_embedding(processed_dir: Path, out_path: Path) -> Dict:
    """Multi-hot category vectors, rows in items.csv item_id order (as dense_reference.load_semantics expects)."""
    items = pd.read_csv(Path(processed_dir) / "items.csv").sort_values("item_id").reset_index(drop=True)
    cats = [parse_categories(s) for s in items.get("item_features", pd.Series([""] * len(items)))]
    vocab = sorted({c for cs in cats for c in cs})
    col = {c: j for j, c in enumerate(vocab)}
    emb = np.zeros((len(items), max(1, len(vocab))), dtype=np.float32)
    for r, cs in enumerate(cats):
        for c in cs:
            emb[r, col[c]] = 1.0
    np.save(out_path, emb)
    n_cat = np.array([len(c) for c in cats])
    return {"items": int(len(items)), "categories": int(len(vocab)), "items_without_category": int((n_cat == 0).sum()),
            "mean_categories_per_item": float(n_cat.mean()),
            "distinct_category_sets": int(len({tuple(c) for c in cats}))}
