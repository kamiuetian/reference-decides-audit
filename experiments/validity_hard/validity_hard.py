"""Validity hardening of the history-predictiveness result (EXPERIMENT_PLAN_validity_hard.md)."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

import dense_reference as dr
import pop_matched as pm

SVD_SEED = 20261210
WINDOWS = (1, 3, 10, None)  # None = all training items


def svd_item_embeddings(items: pd.DataFrame, train: pd.DataFrame, k: int = 64) -> np.ndarray:
    """Rank-k truncated SVD item factors of the binary training user-item matrix (rows ordered as items.csv by item_id)."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import svds
    ids = items.sort_values("item_id")["item_id"].astype(int).tolist()
    row = {i: r for r, i in enumerate(ids)}
    t = train.drop_duplicates(["user_id", "item_id"])
    t = t[t["item_id"].astype(int).isin(row)]
    users = {int(u): r for r, u in enumerate(sorted(t["user_id"].astype(int).unique()))}
    X = csr_matrix((np.ones(len(t)), ([users[int(u)] for u in t["user_id"]], [row[int(i)] for i in t["item_id"]])),
                   shape=(len(users), len(ids)))
    k = min(k, min(X.shape) - 1)
    v0 = np.random.default_rng(SVD_SEED).random(min(X.shape))
    _, s, vt = svds(X.astype(np.float64), k=k, v0=v0)
    return (vt.T * np.sqrt(s)).astype(np.float32)


def with_window(sem: dr.Semantics, train: pd.DataFrame, w: Optional[int]) -> dr.Semantics:
    """Same embeddings, user state = normalized sum of the last w training items (all if w is None)."""
    train = train.sort_values(["user_id", "timestamp"], kind="mergesort")
    st = {}
    for u, g in train.groupby("user_id", sort=False):
        seq = [int(i) for i in g["item_id"] if int(i) in sem.row]
        if not seq:
            continue
        sel = seq if w is None else seq[-w:]
        v = sem.emb[[sem.row[i] for i in sel]].sum(axis=0)
        n = float(np.linalg.norm(v))
        if n > 0:
            st[int(u)] = (v / n).astype(np.float32)
    return dr.Semantics(emb=sem.emb, row=sem.row, state3=st, profile=sem.profile)


def upload_days(item_daily: Path, items: pd.DataFrame) -> Dict[int, float]:
    """item_id -> upload date in days (first non-null upload_dt per video)."""
    f = pd.read_csv(item_daily, usecols=["video_id", "upload_dt"])
    f["d"] = pd.to_datetime(f["upload_dt"], errors="coerce")
    f = f.dropna(subset=["d"]).groupby("video_id", as_index=False)["d"].min()
    f["days"] = (f["d"] - f["d"].min()).dt.days.astype(float)
    m = items[["item_id", "item_raw"]].merge(f, left_on="item_raw", right_on="video_id")
    return {int(i): float(d) for i, d in zip(m["item_id"], m["days"])}


def age_pop_auc(sem, test: pd.DataFrame, seen: Dict[int, set], counts: Dict[int, int], days: Dict[int, float],
                n_neg: int = 50, window: int = 25, seed: int = 20261210, n_boot: int = 2000) -> Dict:
    """AG: positives vs negatives from the same upload week, nearest in training count."""
    rng = np.random.default_rng(seed)
    week = {i: int(d // 7) for i, d in days.items() if i in sem.row}
    bins: Dict[int, np.ndarray] = {}
    for b in set(week.values()):
        its = [i for i, wk in week.items() if wk == b]
        its.sort(key=lambda i: counts.get(i, 0))
        bins[b] = np.array(its)
    cnt_sorted = {b: np.array([counts.get(int(i), 0) for i in a]) for b, a in bins.items()}
    lp = lambda xs: np.log1p(np.array([counts.get(int(i), 0) for i in xs], dtype=float))  # noqa: E731
    dd = lambda xs: np.array([days[int(i)] for i in xs], dtype=float)  # noqa: E731
    a, ap, ad = [], [], []
    for u, g in test.groupby("user_id"):
        u = int(u)
        if u not in sem.state3:
            continue
        s = seen.get(u, set())
        pos = sorted({int(i) for i in g["item_id"] if int(i) in week and int(i) not in s})
        if not pos:
            continue
        excl = s | set(pos)
        m = max(1, math.ceil(n_neg / len(pos)))
        neg = []
        for i in pos:
            arr, c = bins[week[i]], cnt_sorted[week[i]]
            r = int(np.searchsorted(c, counts.get(i, 0)))
            pool = arr[max(0, r - window): r + window + 1]
            pool = [int(x) for x in pool if int(x) not in excl]
            if pool:
                neg += [int(x) for x in rng.choice(pool, size=min(m, len(pool)), replace=False)]
        if not neg:
            continue
        sp = np.array([sem.ref(u, pos)[i] for i in pos]); sn = np.array([sem.ref(u, neg)[i] for i in neg])
        a.append(pm._auc(sp, sn)); ap.append(pm._auc(lp(pos), lp(neg))); ad.append(pm._auc(dd(pos), dd(neg)))
    out = pm._ci(a, rng, n_boot)
    out["pop_balance_auc"] = float(np.mean(ap)); out["age_balance_auc"] = float(np.mean(ad))
    return out


def duration_stratified_pairs(processed_dir: Path, small_matrix: Path, seen: Dict[int, set],
                              n_bins: int = 10, hi_q: float = 0.8, lo_q: float = 0.2):
    """SMD: liked/rejected = top/bottom watch-ratio quintile within video-duration deciles."""
    p = Path(processed_dir)
    users = pd.read_csv(p / "users.csv")[["user_id", "user_raw"]]
    items = pd.read_csv(p / "items.csv")[["item_id", "item_raw"]]
    raw = pd.read_csv(small_matrix, usecols=["user_id", "video_id", "watch_ratio", "video_duration"])
    raw = raw.rename(columns={"user_id": "user_raw", "video_id": "item_raw"})
    raw = raw.groupby(["user_raw", "item_raw"], as_index=False).agg(watch_ratio=("watch_ratio", "max"),
                                                                     video_duration=("video_duration", "max"))
    dur = raw.groupby("item_raw")["video_duration"].max()
    dbin = pd.qcut(dur.rank(method="first"), n_bins, labels=False)
    raw["bin"] = raw["item_raw"].map(dbin)
    q_hi = raw.groupby("bin")["watch_ratio"].quantile(hi_q); q_lo = raw.groupby("bin")["watch_ratio"].quantile(lo_q)
    raw["liked"] = raw["watch_ratio"] >= raw["bin"].map(q_hi)
    raw["rejected"] = raw["watch_ratio"] <= raw["bin"].map(q_lo)
    j = raw.merge(users, on="user_raw").merge(items, on="item_raw")
    out, logdur = {}, {}
    for _, r in j[["item_id", "video_duration"]].drop_duplicates("item_id").iterrows():
        logdur[int(r.item_id)] = float(np.log1p(max(r.video_duration, 0)))
    for u, g in j.groupby("user_id"):
        s = seen.get(int(u), set())
        pos = [int(i) for i in g.loc[g.liked, "item_id"] if int(i) not in s]
        neg = [int(i) for i in g.loc[g.rejected, "item_id"] if int(i) not in s]
        if pos and neg:
            out[int(u)] = {"pos": pos, "neg": neg}
    return out, logdur


def duration_balance(pairs, logdur, seed: int = 20261210, n_boot: int = 2000) -> Dict:
    rng = np.random.default_rng(seed)
    a = [pm._auc(np.array([logdur[i] for i in d["pos"]]), np.array([logdur[i] for i in d["neg"]])) for d in pairs.values()]
    return pm._ci(a, rng, n_boot)


def decide(res: Dict) -> Dict:
    """Decision rules D1 and D2 of the plan. res[ref]['w3']['R'|'A'], res[ref]['w{w}'], res[ref]['AG'], res[ref]['SMD']."""
    pc = res["svd64"]["w3"]
    d1 = bool(pc["R"]["ci"][0] > 0.55 and pc["A"]["ci"][0] > 0.55)
    cond = {}
    for ref in ("mml12", "bgezh"):
        r = res[ref]
        c = {}
        for w in ("w1", "w3", "w10", "wall"):
            for k in ("R", "A"):
                c[f"{k}@{w}"] = bool(r[w][k]["ci"][1] < 0.5)
        if r.get("AG") is not None:
            c["AG@w3"] = bool(r["AG"]["ci"][1] < 0.5)
        c["SMD@w3"] = bool(r["SMD"]["ci"][1] < 0.5)
        cond[ref] = c
    robust = all(all(v.values()) for v in cond.values())
    return {"D1_positive_control_passes": d1, "D2_conditions": cond, "D2_robust": bool(robust and d1),
            "D2_failing_conditions": {ref: [k for k, v in c.items() if not v] for ref, c in cond.items()}}
