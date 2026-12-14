"""Popularity-matched history-predictiveness test (EXPERIMENT_PLAN_pop_matched_v2.md)."""
from __future__ import annotations

import math
from typing import Dict, Sequence

import numpy as np
import pandas as pd


def pop_rank(counts: Dict[int, int], items: Sequence[int], seed: int = 20261208) -> np.ndarray:
    """Items ordered by training count (descending), ties broken at random with a fixed seed."""
    items = np.asarray([int(i) for i in items])
    c = np.array([counts.get(int(i), 0) for i in items], dtype=float)
    tie = np.random.default_rng(seed).random(len(items))
    return items[np.lexsort((tie, -c))]


def _auc(sp: np.ndarray, sn: np.ndarray) -> float:
    return float((sp[:, None] > sn[None, :]).mean() + 0.5 * (sp[:, None] == sn[None, :]).mean())


def _ci(a, rng, n_boot):
    a = np.asarray(a, dtype=float)
    boots = np.array([a[rng.integers(0, len(a), len(a))].mean() for _ in range(n_boot)])
    return {"auc": float(a.mean()), "ci": [float(np.quantile(boots, .025)), float(np.quantile(boots, .975))],
            "n_users": int(len(a))}


def auc_suite(sem, test: pd.DataFrame, seen: Dict[int, set], counts: Dict[int, int], n_neg: int = 50,
              seed: int = 20261208, n_boot: int = 2000, window: int = 25) -> Dict:
    """Variants A, B, C, R, P1, P2 of the plan for one reference."""
    rng = np.random.default_rng(seed)
    all_items = np.array(sorted(sem.row))
    order_items = pop_rank(counts, all_items, seed)
    rank_of = {int(i): r for r, i in enumerate(order_items)}
    n_all = len(order_items)
    logpop = lambda xs: np.log1p(np.array([counts.get(int(i), 0) for i in xs], dtype=float))  # noqa: E731
    res = {k: [] for k in ("A", "B", "C", "R", "P1", "P2")}
    test = test.sort_values(["user_id", "timestamp"], kind="mergesort")
    for u, g in test.groupby("user_id", sort=False):
        u = int(u)
        if u not in sem.state3:
            continue
        s = seen.get(u, set())
        order = [int(i) for i in g["item_id"] if int(i) in sem.row and int(i) not in s]
        pos = sorted(set(order))
        if not pos:
            continue
        excl = s | set(pos)

        def matched(ps):
            m = max(1, math.ceil(n_neg / len(ps)))
            neg = []
            for i in ps:
                r = rank_of[i]
                lo = max(0, r - window); hi = min(n_all, r + window + 1)
                pool = order_items[lo:hi]
                cand = rng.choice(pool, size=min(len(pool), 4 * m), replace=False)
                neg += [int(x) for x in cand if int(x) not in excl][:m]
            return neg

        neg_m = matched(pos)
        rnd = [int(i) for i in rng.choice(all_items, size=min(len(all_items), n_neg * 3), replace=False)
               if int(i) not in excl][:n_neg]
        sc = lambda items, kind="state3": np.array([sem.ref(u, items, kind)[i] for i in items])  # noqa: E731
        if neg_m:
            res["A"].append(_auc(sc(pos), sc(neg_m)))
            res["P2"].append(_auc(logpop(pos), logpop(neg_m)))
            if u in sem.profile:
                res["C"].append(_auc(sc(pos, "profile"), sc(neg_m, "profile")))
        nxt = [order[0]]
        neg_n = matched(nxt)
        if neg_n:
            res["B"].append(_auc(sc(nxt), sc(neg_n)))
        if rnd:
            res["R"].append(_auc(sc(pos), sc(rnd)))
            res["P1"].append(_auc(logpop(pos), logpop(rnd)))
    out = {k: _ci(v, rng, n_boot) for k, v in res.items() if v}
    out["passes_v2_pop"] = bool(out["A"]["ci"][0] > 0.55)
    out["matching_ok"] = bool(0.45 <= out["P2"]["auc"] <= 0.55)
    return out
