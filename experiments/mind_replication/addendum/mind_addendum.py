"""Negative control and cold-start test on MIND-small (EXPERIMENT_PLAN_mind_addendum.md). Reuses mind_replication unchanged."""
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
    E = {"text": mr.normed(text_emb), "perm": mr.normed(mr.placebo(text_emb, "perm")), "gauss": mr.normed(mr.placebo(text_emb, "gauss"))}
    warm = pop > 0
    ev = p.imps[(p.imps.split == "test") & (p.imps.cands.map(len) >= mr.MIN_CANDS) & (p.imps.labels.map(lambda y: int(y.sum())) >= 1)]
    rows, cold_c, cold_pos = [], [], []
    for r in ev.itertuples(index=False):
        h = hist.before(r.uid, r.time)
        st = {k: mr.state_vec(E[k], h) for k in E}
        if st["text"] is None:
            continue
        c, y = r.cands, r.labels
        pos, neg = y == 1, y == 0
        cold_c.append(float((~warm[c]).mean())); cold_pos.append(float((~warm[c[pos]]).mean()))
        sc = {k: E[k][c] @ st[k] for k in E}
        ssv = mr.state_vec(svd_n, h)
        sc["svd"] = svd_n[c] @ ssv if ssv is not None else None
        uv = svd_user.get(r.uid)
        sc["mf"] = svd_item[c] @ uv if uv is not None else None
        sc["B"] = mr.b_scores(T, pop, h, c)
        row = {"uid": r.uid}
        for k, v in sc.items():
            row[k] = mr.auc(v[pos], v[neg]) if v is not None else np.nan
        w = warm[c]
        for k in ("svd", "mf", "B"):
            v = sc[k]
            row[k + "_warm"] = (mr.auc(v[pos & w], v[neg & w]) if (v is not None and (pos & w).any() and (neg & w).any()) else np.nan)
        rows.append(row)
    A = pd.DataFrame(rows); A.to_csv(out / "addendum_auc.csv.gz", index=False)
    res = {k: mr.boot(mr.user_means(A, k).values, 2000) for k in A.columns if k != "uid"}
    rec = {"n_impressions": int(len(A)), "cold_share_candidates": float(np.mean(cold_c)), "cold_share_clicked": float(np.mean(cold_pos)),
           "auc": res}
    t = res["text"]
    rec["A1_text_credited"] = bool(all((res[pl]["ci_low"] <= 0.5 <= res[pl]["ci_high"]) or (res[pl]["ci_high"] < t["ci_low"])
                                       for pl in ("perm", "gauss")))
    gain = {k: res[k + "_warm"]["effect"] - res[k]["effect"] for k in ("svd", "mf", "B")}
    rec["A2_warm_gain"] = gain
    rec["A2_cold_start_supported"] = bool(rec["cold_share_clicked"] > 0.5 and max(gain.values()) >= 0.05)
    (out / "addendum_record.json").write_text(json.dumps(rec, indent=1, default=float))
    log(json.dumps({k: v for k, v in rec.items() if k != "auc"}, indent=1, default=float))
    for k, v in res.items():
        log(f"{k:10s} {v['effect']:.4f} [{v['ci_low']:.4f}, {v['ci_high']:.4f}] n={v['n_users']}")
    return rec
