"""Exploratory (requested by referee report v16): addendum 3 with its per-impression rows saved, so that popularity can be paired with the addendum-2 scores. Reuses mind_replication."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import mind_replication as mr


def run(data_dir: Path, out: Path, log=print) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    news, beh = mr.load(data_dir)
    p = mr.prepare(news, beh)
    n = len(p.nid)
    hist = mr.History(p)
    T, pop = mr.transitions_and_pop(p, hist, n)
    rp = mr.RecentPop(p.clicks)
    warm = pop > 0
    ev = p.imps[(p.imps.split == "test") & (p.imps.cands.map(len) >= mr.MIN_CANDS) & (p.imps.labels.map(lambda y: int(y.sum())) >= 1)]
    rows, sizes = [], []
    text_ok = {}
    for r in ev.itertuples(index=False):
        h = hist.before(r.uid, r.time)
        if not h:
            continue
        c, y = r.cands, r.labels
        w = warm[c]; pos, neg = (y == 1) & w, (y == 0) & w
        if not pos.any() or not neg.any():
            continue
        sizes.append((len(c), int(w.sum())))
        sc = {"train_pop": np.log1p(pop[c]), "recent_pop": rp(c, r.time)}
        rows.append({"uid": r.uid, "time": str(r.time), **{k: mr.auc(v[pos], v[neg]) for k, v in sc.items()}})
    A = pd.DataFrame(rows); A.to_csv(out / "warm_pop_auc.csv.gz", index=False)
    res = {k: mr.boot(mr.user_means(A, k).values, 2000) for k in A.columns if k not in ("uid", "time")}
    s = np.array(sizes)
    rec = {"n_impressions": int(len(A)), "auc": res, "mean_shown": float(s[:, 0].mean()), "mean_warm_shown": float(s[:, 1].mean())}
    (out / "addendum4_record.json").write_text(json.dumps(rec, indent=1, default=float))
    log(json.dumps(rec, indent=1, default=float))
    return rec
