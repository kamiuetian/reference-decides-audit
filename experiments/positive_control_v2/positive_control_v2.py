"""Repaired positive control for engagement validity (EXPERIMENT_PLAN_positive_control_v2.md). Pure functions."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd

SVD_SEED = 20261210
HOLDOUT_SEED = 20261215


def svd_factors(items: pd.DataFrame, hist: pd.DataFrame, k: int = 64) -> Tuple[np.ndarray, Dict[int, np.ndarray]]:
    """Rank-k truncated SVD of the binary history matrix. Item rows in items.csv item_id order (zero rows for items
    without history); user factors U*sqrt(s), item factors V*sqrt(s), so user . item approximates the matrix entry."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import svds
    ids = items.sort_values("item_id")["item_id"].astype(int).tolist()
    row = {i: r for r, i in enumerate(ids)}
    t = hist.drop_duplicates(["user_id", "item_id"])
    t = t[t["item_id"].astype(int).isin(row)]
    users = sorted(t["user_id"].astype(int).unique())
    urow = {u: r for r, u in enumerate(users)}
    X = csr_matrix((np.ones(len(t)), ([urow[int(u)] for u in t["user_id"]], [row[int(i)] for i in t["item_id"]])),
                   shape=(len(users), len(ids)))
    k = min(k, min(X.shape) - 1)
    v0 = np.random.default_rng(SVD_SEED).random(min(X.shape))
    u_, s, vt = svds(X.astype(np.float64), k=k, v0=v0)
    item = (vt.T * np.sqrt(s)).astype(np.float32)
    user = {u: (u_[r] * np.sqrt(s)).astype(np.float32) for u, r in urow.items()}
    return item, user


@dataclass
class ScoreSem:
    """auc_suite-compatible scorer whose 'reference' is a model score user . item (not a similarity to history)."""
    item: np.ndarray
    row: Dict[int, int]
    state3: Dict[int, np.ndarray]
    profile: Dict[int, np.ndarray] = field(default_factory=dict)

    def ref(self, user: int, items: Iterable[int], kind: str = "state3") -> Dict[int, float]:
        vec = self.state3.get(int(user)) if kind == "state3" else None
        if vec is None:
            return {}
        items = [int(i) for i in items if int(i) in self.row]
        if not items:
            return {}
        sc = self.item[[self.row[i] for i in items]] @ vec
        return {i: float(x) for i, x in zip(items, sc)}


def item_rows(items: pd.DataFrame) -> Dict[int, int]:
    ids = items.sort_values("item_id")["item_id"].astype(int).tolist()
    return {i: r for r, i in enumerate(ids)}


def restrict(sem, keep: Iterable[int]):
    """Copy of a Semantics/ScoreSem whose item universe (positives and negatives of auc_suite) is `keep`."""
    keep = set(int(i) for i in keep)
    new_row = {i: r for i, r in sem.row.items() if i in keep}
    obj = object.__new__(type(sem))
    obj.__dict__.update(sem.__dict__)
    obj.row = new_row
    return obj


def warm_items(hist: pd.DataFrame) -> set:
    return set(int(i) for i in hist["item_id"].unique())


def holdout_split(train: pd.DataFrame, frac: float = 0.2, min_n: int = 5, seed: int = HOLDOUT_SEED
                  ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Per user with >= min_n training interactions, hold out round(frac * n) interactions at random."""
    rng = np.random.default_rng(seed)
    keep, held = [], []
    for u, g in train.sort_values(["user_id", "timestamp"], kind="mergesort").groupby("user_id", sort=True):
        n = len(g)
        if n < min_n:
            keep.append(g); continue
        m = max(1, int(round(frac * n)))
        idx = rng.choice(n, size=m, replace=False)
        mask = np.zeros(n, dtype=bool); mask[idx] = True
        held.append(g[mask]); keep.append(g[~mask])
    return pd.concat(keep, ignore_index=True), pd.concat(held, ignore_index=True)


def passes(r: Optional[Dict]) -> Optional[bool]:
    if r is None:
        return None
    return bool(r["R"]["ci"][0] > 0.55 and r["A"]["ci"][0] > 0.55)


def decide(res: Dict) -> Dict:
    """res[variant][name] = auc_suite output (dict with 'R', 'A'). Variants: warm, mf, teststart, holdout."""
    s = {c: passes(res.get("holdout", {}).get(c)) for c in ("svd64", "mf")}
    sanity = any(bool(v) for v in s.values())
    ctrl = {}
    for v, names in (("warm", ("svd64", "mf")), ("mf", ("mf",)), ("teststart", ("svd64", "mf"))):
        for c in names:
            ctrl[f"{c}@{v}"] = passes(res.get(v, {}).get(c))
    passing = [k for k, v in ctrl.items() if v]
    refs = {}
    for k in passing:
        v = k.split("@")[1]
        if v == "mf":
            v = "main"  # main split: references judged on the main-split w3 results of cd72b5a (res["main"])
        for r in ("minilm_id", "mml12", "bgezh"):
            x = res.get(v, {}).get(r)
            if x is not None:
                refs[f"{r}@{v}"] = "passes" if x["A"]["ci"][0] > 0.55 else "fails"
    return {"S_sanity_instrument_sensitive": sanity, "S_by_control": s, "P_controls": ctrl,
            "P_passing_controls": passing, "P_any_control_passes": bool(passing), "reference_verdicts": refs}
