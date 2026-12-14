"""Q1 consequence (EXPERIMENT_PLAN_cat_reference.md): R_cat is constant within >5% of lists, so the Q2/Q3 contrasts are
recomputed on the user-seed pairs where it is non-constant (R_tau defined) for both arms of each contrast.
Usage: python cat_informative_subset.py <cat_seeds_dir> <out_csv>
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

S, OUT = Path(sys.argv[1]), Path(sys.argv[2])
MEAS = ("own", "c_b", "r_tau")
rows = pd.concat([pd.read_csv(f, usecols=["seed", "arm", "user_id"] + list(MEAS))
                  for f in sorted(glob.glob(str(S / "seed_*.csv.gz")))], ignore_index=True)
seeds = sorted(rows.seed.unique()); users = sorted(rows.user_id.unique()); H, n = len(seeds), len(users)


def wide(arm, m):
    s = rows[rows.arm == arm].set_index(["seed", "user_id"])[m]
    return s.reindex(pd.MultiIndex.from_product([seeds, users])).to_numpy(float).reshape(H, n)


def wmean(mat, W, V):
    mask = np.isfinite(mat); w = np.outer(W, V) * mask
    return float((w * np.where(mask, mat, 0)).sum() / w.sum())


mats, share = {}, {}
for a, b in (("G-grid@1.00", "BC"), ("PU", "G-conf"), ("PU", "G-acc")):
    ok = np.isfinite(wide(a, "r_tau")) & np.isfinite(wide(b, "r_tau"))
    share[f"{a}-{b}"] = float(ok.mean())
    for m in MEAS:
        d = wide(a, m) - wide(b, m)
        mats[(f"{a}-{b}", m)] = np.where(ok, d, np.nan)
rng = np.random.default_rng(20261214)
pts = {k: wmean(v, np.ones(H), np.ones(n)) for k, v in mats.items()}
dr = {k: np.empty(10_000) for k in mats}
for i in range(10_000):
    W = rng.multinomial(H, np.full(H, 1 / H)); V = rng.multinomial(n, np.full(n, 1 / n))
    for k, v in mats.items():
        dr[k][i] = wmean(v, W, V)
out = []
for (c, m), p in pts.items():
    lo, hi = np.nanquantile(dr[(c, m)], [0.025, 0.975])
    out.append({"contrast": c.replace("G-grid@1.00", "EV").replace("PU", "Gate"), "measure": m, "effect": p,
                "ci_low": float(lo), "ci_high": float(hi), "informative_share": share[c]})
pd.DataFrame(out).to_csv(OUT, index=False)
print(pd.DataFrame(out).round(4).to_string())
