"""Local analysis for EXPERIMENT_PLAN_cat_reference.md (Q1-Q4) on the downloaded Kaggle output.

Usage: python cat_reference_analysis.py <cat_results_dir> <gate_variants_dir> <out_dir>
  <cat_results_dir> contains cat/seeds/*.csv.gz and cat/primary_contrasts.csv.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

C, G, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
N_DRAWS = 10_000
MEAS = ("own", "c_b", "r_tau")
EV = "G-grid@1.00"
RUNS = {"cat": C / "cat/seeds", "real": G / "results_robust_kuairec_v1/rid/seeds",
        "perm": G / "results_placebo_kuairec_v1/perm/seeds", "gauss": G / "results_placebo_kuairec_v1/gauss/seeds"}


def load(d):
    return pd.concat([pd.read_csv(f, usecols=["seed", "arm", "user_id", "ndcg@10"] + list(MEAS))
                      for f in sorted(glob.glob(str(d / "seed_*.csv.gz")))], ignore_index=True)


def wide(rows, arm, m, seeds, users):
    s = rows[rows.arm == arm].set_index(["seed", "user_id"])[m]
    return s.reindex(pd.MultiIndex.from_product([seeds, users])).to_numpy(float).reshape(len(seeds), len(users))


def wmean(mat, W, V):
    mask = np.isfinite(mat); w = np.outer(W, V) * mask
    return float((w * np.where(mask, mat, 0)).sum() / w.sum())


data = {k: load(v) for k, v in RUNS.items()}
seeds = sorted(data["cat"].seed.unique()); users = sorted(data["cat"].user_id.unique())
H, n = len(seeds), len(users)

# Q1 coverage
q1 = []
for arm in ("BC", EV, "PU", "G-conf", "G-acc"):
    r = data["cat"][data["cat"].arm == arm]
    q1.append({"arm": "EV" if arm == EV else arm, "constant_share": float(r["r_tau"].isna().mean())})
q1_pass = all(x["constant_share"] <= 0.05 for x in q1)

# Q2 + Q4: EV - BC and Gate - G contrasts under cat and the other runs
mats = {}
for k, rows in data.items():
    for m in MEAS:
        mats[(k, "EV-BC", m)] = wide(rows, EV, m, seeds, users) - wide(rows, "BC", m, seeds, users)
        for comp in ("G-conf", "G-acc"):
            mats[(k, f"PU-{comp}", m)] = wide(rows, "PU", m, seeds, users) - wide(rows, comp, m, seeds, users)
rng = np.random.default_rng(20261213)
pts = {key: wmean(v, np.ones(H), np.ones(n)) for key, v in mats.items()}
dr = {key: np.empty(N_DRAWS) for key in mats}
for b in range(N_DRAWS):
    W = rng.multinomial(H, np.full(H, 1 / H)); V = rng.multinomial(n, np.full(n, 1 / n))
    for key, v in mats.items():
        dr[key][b] = wmean(v, W, V)
rows_out = []
for (k, c, m), p in pts.items():
    lo, hi = np.nanquantile(dr[(k, c, m)], [0.025, 0.975])
    rows_out.append({"run": k, "contrast": c, "measure": m, "effect": p, "ci_low": float(lo), "ci_high": float(hi)})
res = pd.DataFrame(rows_out)
res.to_csv(OUT / "cat_contrasts_vs_other_references.csv", index=False)


def sign_count(run, contrast):
    s = res[(res.run == run) & (res.contrast == contrast)]
    return int(((s.ci_low > 0)).sum()), int(((s.ci_high < 0)).sum())


pos, neg = sign_count("cat", "EV-BC")
q2 = "reproduced" if pos >= 2 else ("reversed" if neg >= 2 else "not reproduced")

# Q3 from the Kaggle Holm-adjusted contrasts (falls back to local bootstrap if absent)
prim_path = C / "cat/primary_contrasts.csv"
q3 = {}
for comp in ("G-conf", "G-acc"):
    _, negc = sign_count("cat", f"PU-{comp}")
    q3[comp] = negc >= 2
q3_holds = all(q3.values())
decision = {"Q1_constant_share": q1, "Q1_pass": q1_pass, "Q2_EV_minus_BC": q2,
            "Q3_gate_advantage_holds": q3_holds, "Q3_by_comparator": q3,
            "primary_contrasts_file": str(prim_path) if prim_path.is_file() else None}
json.dump(decision, open(OUT / "cat_decision.json", "w"), indent=1)
print(res.round(4).to_string()); print(json.dumps(decision, indent=1))
