"""Exploratory local statistics on the MIND replication outputs (requested by referee reports v11/v12).

1. NDCG@10 per arm (gate under R_text), 2,000-draw user bootstrap.
2. Near-null rule for EV - BC under R_text against both placebos: significance rule (paper S16) and magnitude
   criterion (informative if the real-minus-placebo difference excludes zero and is >= 25% of |real|; near-null if
   its interval lies within +-25% of |real|; else inconclusive). Joint user bootstrap.
3. Paired R_text - R_cat AUC difference on the warm-item subset of addendum 2 (per-user means, user bootstrap).

Usage: python mind_local_stats.py results/inputs/arm_rows_test.csv.gz results/inputs/warm_auc.csv.gz results/local_ndcg_nearnull.json
(inputs are the Kaggle outputs of the main run and of addendum 2, copied into results/inputs/)
"""
import json
import sys

import numpy as np
import pandas as pd

rows_path, warm_path, out_path = sys.argv[1:4]
rng = np.random.default_rng(20261217)


def boot(v, n=2000):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    b = np.array([v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)])
    lo, hi = np.quantile(b, [.025, .975])
    return {"effect": float(v.mean()), "ci_low": float(lo), "ci_high": float(hi), "n_users": int(len(v))}


r = pd.read_csv(rows_path)
out = {"ndcg": {}}
t = r[(r.gate_ref == "text") & (r.scored_ref == "text")]
for arm in ("BC", "EV", "Gate", "G-conf", "G-acc"):
    out["ndcg"][arm] = boot(t[t.arm == arm].groupby("uid").ndcg.mean().values)


def evbc(g, m):
    s = r[(r.gate_ref == g) & (r.scored_ref == g)]
    return s[s.arm == "EV"].groupby("uid")[m].mean() - s[s.arm == "BC"].groupby("uid")[m].mean()


cells = {}
for m in ("own", "c_b", "r_tau"):
    real = evbc("text", m); R = abs(float(real.mean()))
    for pl in ("perm", "gauss"):
        d = (real - evbc(pl, m)).dropna()
        b = boot(d.values)
        sig = not (b["ci_low"] <= 0 <= b["ci_high"])
        mag = ("informative" if (sig and abs(b["effect"]) >= 0.25 * R) else
               ("near-null" if (b["ci_low"] > -0.25 * R and b["ci_high"] < 0.25 * R) else "inconclusive"))
        cells[f"{m}/{pl}"] = {"real": float(real.mean()), "diff": b, "significant": sig, "magnitude_rule": mag}
sig_inf = sum(all(cells[f"{m}/{pl}"]["significant"] for pl in ("perm", "gauss")) for m in ("own", "c_b", "r_tau")) >= 2
out["near_null"] = {"cells": cells, "significance_rule": "informative" if sig_inf else "near-null"}

w = pd.read_csv(warm_path)
um = w.groupby("uid")[["text", "cat"]].mean().dropna()
out["warm_text_minus_cat"] = boot((um["text"] - um["cat"]).values)
json.dump(out, open(out_path, "w"), indent=1, default=float)
print(json.dumps({"ndcg": {k: round(v["effect"], 4) for k, v in out["ndcg"].items()},
                  "near_null": out["near_null"]["significance_rule"],
                  "magnitude": {k: v["magnitude_rule"] for k, v in cells.items()},
                  "warm_text_minus_cat": out["warm_text_minus_cat"]}, indent=1))
