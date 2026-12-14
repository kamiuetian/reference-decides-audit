"""Accuracy floor and candidate-pool ceiling (EXPERIMENT_PLAN_accuracy_floor.md). No pipeline model is used."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from rga.eval.metrics import ndcg_at_k, recall_at_k

K = 10
POOL_ARMS = ("Random-pool", "MostPop-pool", "CF-pool", "Retrieval-pool", "MF-pool", "Oracle-pool")
GLOBAL_ARMS = ("Random-global", "MostPop-global", "MF-global")


def _top(scores: Dict[int, float], k: int = K) -> List[int]:
    return [int(i) for i, _ in sorted(scores.items(), key=lambda p: (-p[1], p[0]))[:k]]


def floor_seed(candidates: Dict[int, Dict], train: pd.DataFrame, test: pd.DataFrame, item_ids: List[int],
               counts: Dict[int, int], mf_item: np.ndarray, mf_user: Dict[int, np.ndarray], seed: int) -> pd.DataFrame:
    """Per test user and arm: ndcg@10, recall@10; plus pool size and positive-in-pool share."""
    rng = np.random.default_rng(seed)
    seen = {int(u): set(int(i) for i in g["item_id"]) for u, g in train.groupby("user_id")}
    pos = {int(u): set(int(i) for i in g["item_id"]) for u, g in test.groupby("user_id")}
    all_items = np.asarray(sorted(int(i) for i in item_ids))
    row = {int(i): r for r, i in enumerate(all_items)}
    pop_all = np.array([counts.get(int(i), 0) for i in all_items], dtype=float)
    pop_order = all_items[np.lexsort((all_items, -pop_all))]
    rows = []
    for u, rel in pos.items():
        s = seen.get(u, set())
        out = {"seed": seed, "user_id": u}
        rec = candidates.get(u)
        pool = [int(i) for i in (rec or {}).get("items", []) if int(i) not in s]
        out["pool_size"] = len(pool)
        out["pos_in_pool"] = len(rel & set(pool)) / len(rel) if rel else 0.0
        lists = {}
        if pool:
            lists["Random-pool"] = [int(x) for x in rng.permutation(pool)[:K]]
            lists["MostPop-pool"] = _top({i: float(counts.get(i, 0)) for i in pool})
            cf = rec.get("cf_scores") or {}
            lists["CF-pool"] = _top({i: float(cf.get(i, 0.0)) for i in pool})
            cs = rec.get("candidate_scores") or {}
            lists["Retrieval-pool"] = _top({i: float(cs.get(i, 0.0)) for i in pool})
            uv = mf_user.get(u)
            if uv is not None:
                sc = mf_item[[row[i] for i in pool if i in row]] @ uv
                lists["MF-pool"] = _top(dict(zip([i for i in pool if i in row], map(float, sc))))
            hits = [i for i in pool if i in rel]
            lists["Oracle-pool"] = (hits + [i for i in pool if i not in rel])[:K]
        # global arms over all unseen items
        unseen = np.setdiff1d(all_items, np.fromiter(s, dtype=all_items.dtype, count=len(s))) if s else all_items
        lists["Random-global"] = [int(x) for x in rng.choice(unseen, size=min(K, len(unseen)), replace=False)]
        mp = []
        for i in pop_order:
            if int(i) not in s:
                mp.append(int(i))
                if len(mp) == K:
                    break
        lists["MostPop-global"] = mp
        uv = mf_user.get(u)
        if uv is not None:
            sc = mf_item @ uv
            if s:
                sc = sc.copy(); sc[[row[i] for i in s if i in row]] = -np.inf
            top = np.argpartition(-sc, K)[:K]
            top = top[np.lexsort((all_items[top], -sc[top]))]
            lists["MF-global"] = [int(all_items[j]) for j in top]
        for arm in POOL_ARMS + GLOBAL_ARMS:
            L = lists.get(arm)
            out[f"{arm}|ndcg@10"] = ndcg_at_k(L, rel, K) if L else 0.0
            out[f"{arm}|recall@10"] = recall_at_k(L, rel, K) if L else 0.0
        rows.append(out)
    return pd.DataFrame(rows)


def summarise(rows: pd.DataFrame, n_boot: int = 2000, seed: int = 20261215) -> pd.DataFrame:
    per_user = rows.drop(columns=["seed"]).groupby("user_id").mean()
    rng = np.random.default_rng(seed)
    n = len(per_user)
    idx = [rng.integers(0, n, n) for _ in range(n_boot)]
    out = []
    for col in per_user.columns:
        v = per_user[col].to_numpy(float)
        b = np.array([v[i].mean() for i in idx])
        arm, _, metric = col.partition("|")
        out.append({"arm": arm, "metric": metric or col, "mean": float(v.mean()),
                    "ci_low": float(np.quantile(b, .025)), "ci_high": float(np.quantile(b, .975)), "n_users": n})
    return pd.DataFrame(out)
