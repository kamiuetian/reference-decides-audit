"""Self-applied checks requested by referee report v9 (N3, N4). Existing seed files only; no model is run.

EXPLORATORY. The rule below was written before any of these quantities was computed.

1. Placebo null for RQ1. EV - BC (EV = the alpha=1 global weight, which is the EV list and does not depend on the
   reference; BC likewise) on Conf ("own"), C_b and R_tau, under the real reference R_ID and under the permuted and
   Gaussian placebo references, on KuaiRec and KuaiRand; and the difference real - placebo with a joint shared
   seed-and-user bootstrap (10,000 draws; the same seed and user multiplicities for every run).

   Near-null rule (operational definition of check 4's "near-null", applied identically to both datasets):
   a reference is INFORMATIVE for a contrast if, on at least two of the three conflict measures, the real-minus-
   placebo difference has a 95% interval excluding zero for BOTH placebos; otherwise it is NEAR-NULL for that
   contrast.

2. Constant-list share (check 1 run on every reference with per-user files): share of user-seed lists on which
   the reference is constant (R_tau undefined), per arm, for R_ID (both datasets), R_tag (KuaiRand) and the
   placebos.

Usage: python self_checks.py <gate_variants_dir> <kuairand_placebo_dir> <out_dir>
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

G, PK, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
N_DRAWS = 10_000
MEASURES = ("own", "c_b", "r_tau")
RUNS = {
    "kuairec": {"real": G / "results_robust_kuairec_v1/rid/seeds",
                "perm": G / "results_placebo_kuairec_v1/perm/seeds", "gauss": G / "results_placebo_kuairec_v1/gauss/seeds"},
    "kuairand": {"real": G / "results_robust_kuairand_v1/rid/seeds", "tag": G / "results_robust_kuairand_v1/tag/seeds",
                 "perm": PK / "perm/seeds", "gauss": PK / "gauss/seeds"},
}
EV, BC = "G-grid@1.00", "BC"
ARMS_CONST = ("BC", EV, "PU", "G-conf", "G-acc")


def load(d):
    cols = ["seed", "arm", "user_id"] + list(MEASURES)
    return pd.concat([pd.read_csv(f, usecols=cols) for f in sorted(glob.glob(str(d / "seed_*.csv.gz")))], ignore_index=True)


def wide(rows, arm, m, seeds, users):
    s = rows[rows.arm == arm].set_index(["seed", "user_id"])[m]
    return s.reindex(pd.MultiIndex.from_product([seeds, users], names=["seed", "user_id"])).to_numpy(float).reshape(len(seeds), len(users))


def wmean(mat, W, V):
    mask = np.isfinite(mat)
    w = np.outer(W, V) * mask
    return float((w * np.where(mask, mat, 0)).sum() / w.sum())


out_rows, const_rows, decisions = [], [], {}
for ds, runs in RUNS.items():
    data = {k: load(v) for k, v in runs.items()}
    seeds = sorted(data["real"].seed.unique())
    users = sorted(data["real"].user_id.unique())
    for k, rows in data.items():
        assert sorted(rows.seed.unique()) == seeds, (ds, k)
    H, n = len(seeds), len(users)

    # 2. constant-list share
    for k, rows in data.items():
        for arm in ARMS_CONST:
            r = rows[rows.arm == arm]
            if len(r):
                const_rows.append({"dataset": ds, "reference": k, "arm": "EV" if arm == EV else arm,
                                   "n_lists": len(r), "constant_share": float(r["r_tau"].isna().mean())})

    # 1. placebo null for EV - BC
    eff = {k: {m: wide(rows, EV, m, seeds, users) - wide(rows, BC, m, seeds, users) for m in MEASURES}
           for k, rows in data.items()}
    mats = {}
    for k in eff:
        for m in MEASURES:
            mats[(k, m)] = eff[k][m]
    for pl in ("perm", "gauss"):
        for m in MEASURES:
            mats[(f"real-{pl}", m)] = eff["real"][m] - eff[pl][m]
            if "tag" in eff:
                mats[(f"tag-{pl}", m)] = eff["tag"][m] - eff[pl][m]
    rng = np.random.default_rng(20261212)
    pts = {key: wmean(v, np.ones(H), np.ones(n)) for key, v in mats.items()}
    draws = {key: np.empty(N_DRAWS) for key in mats}
    for b in range(N_DRAWS):
        W = rng.multinomial(H, np.full(H, 1.0 / H)); V = rng.multinomial(n, np.full(n, 1.0 / n))
        for key, v in mats.items():
            draws[key][b] = wmean(v, W, V)
    for (k, m), p in pts.items():
        d = draws[(k, m)]
        lo, hi = np.nanquantile(d, [0.025, 0.975])
        tail = 2 * (1 + min((d <= 0).sum(), (d >= 0).sum())) / (N_DRAWS + 1)
        out_rows.append({"dataset": ds, "quantity": "EV-BC" if "-" not in k else "diff", "run": k, "measure": m,
                         "effect": p, "ci_low": float(lo), "ci_high": float(hi), "p_two_sided": float(min(1.0, tail))})

    def informative(refname):
        excl = []
        for m in MEASURES:
            both = all(
                not (np.nanquantile(draws[(f"{refname}-{pl}", m)], 0.025) <= 0 <= np.nanquantile(draws[(f"{refname}-{pl}", m)], 0.975))
                for pl in ("perm", "gauss"))
            excl.append(both)
        return {"measures_excluding_zero_for_both_placebos": dict(zip(MEASURES, map(bool, excl))),
                "verdict": "informative" if sum(excl) >= 2 else "near-null"}

    decisions[ds] = {"R_ID": informative("real")}
    if "tag" in eff:
        decisions[ds]["R_tag"] = informative("tag")

pd.DataFrame(out_rows).to_csv(OUT / "rq1_placebo_null.csv", index=False)
pd.DataFrame(const_rows).to_csv(OUT / "constant_list_share.csv", index=False)
json.dump(decisions, open(OUT / "near_null_decision.json", "w"), indent=1)
print(pd.DataFrame(out_rows).round(4).to_string())
print(pd.DataFrame(const_rows).round(4).to_string())
print(json.dumps(decisions, indent=1))
