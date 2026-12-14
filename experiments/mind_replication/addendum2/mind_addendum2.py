"""Check 3 on warm candidates (EXPERIMENT_PLAN_mind_addendum2.md). Reuses mind_replication unchanged."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import mind_replication as mr


def run(data_dir: Path, out: Path, text_emb: np.ndarray, log=print) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    news, beh = mr.load(data_dir)
    p = mr.prepare(news, beh)
    n = len(p.nid)
    hist = mr.History(p)
    T, pop = mr.transitions_and_pop(p, hist, n)
    svd_item, svd_user = mr.svd_factors(p, hist, n)
    svd_n = mr.normed(svd_item)
    E = {"text": mr.normed(text_emb), "cat": mr.normed(mr.category_embedding(p)),
         "perm": mr.normed(mr.placebo(text_emb, "perm")), "gauss": mr.normed(mr.placebo(text_emb, "gauss"))}
    warm = pop > 0
    ev = p.imps[(p.imps.split == "test") & (p.imps.cands.map(len) >= mr.MIN_CANDS) & (p.imps.labels.map(lambda y: int(y.sum())) >= 1)]
    rows = []
    for r in ev.itertuples(index=False):
        h = hist.before(r.uid, r.time)
        st = {k: mr.state_vec(E[k], h) for k in E}
        if st["text"] is None:
            continue
        c, y = r.cands, r.labels
        w = warm[c]; pos, neg = (y == 1) & w, (y == 0) & w
        if not pos.any() or not neg.any():
            continue
        sc = {k: E[k][c] @ st[k] for k in E if st[k] is not None}
        ssv = mr.state_vec(svd_n, h)
        if ssv is not None:
            sc["svd"] = svd_n[c] @ ssv
        uv = svd_user.get(r.uid)
        if uv is not None:
            sc["mf"] = svd_item[c] @ uv
        sc["B"] = mr.b_scores(T, pop, h, c)
        rows.append({"uid": r.uid, **{k: mr.auc(v[pos], v[neg]) for k, v in sc.items()}})
    A = pd.DataFrame(rows); A.to_csv(out / "warm_auc.csv.gz", index=False)
    res = {k: mr.boot(mr.user_means(A, k).values, 2000) for k in A.columns if k != "uid"}
    passing = [k for k in ("svd", "mf", "B") if k in res and res[k]["ci_low"] > 0.55]
    verdict = {}
    for ref in ("text", "cat"):
        if not passing:
            verdict[ref] = "inconclusive"
        elif res[ref]["ci_low"] <= 0.55:
            verdict[ref] = "fails"
        else:
            ok = all((res[pl]["ci_low"] <= 0.5 <= res[pl]["ci_high"]) or (res[pl]["ci_high"] < res[ref]["ci_low"]) for pl in ("perm", "gauss"))
            verdict[ref] = "passes" if ok else "not credited (placebo)"
    rec = {"n_impressions": int(len(A)), "auc": res, "passing_controls": passing, "verdict": verdict}
    (out / "addendum2_record.json").write_text(json.dumps(rec, indent=1, default=float))
    log(json.dumps({"passing": passing, "verdict": verdict, "n": len(A)}))
    for k, v in res.items():
        log(f"{k:6s} {v['effect']:.4f} [{v['ci_low']:.4f}, {v['ci_high']:.4f}] n={v['n_users']}")
    return rec
