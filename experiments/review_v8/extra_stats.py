"""Extra statistics requested by referee report v8 (no new model runs; existing seed files only).

1. Decomposition of the gate's own-score advantage over a global weight G:
   PU - G = -A + B - C  with  A = E[(G-BC)+]  (excess above BC removed by per-user selection),
                              B = E[(BC-G)+]  (G's slack below BC, given up by the gate),
                              C = E[BC-PU]    (gate's own slack below BC).
   Each component with a shared seed-and-user bootstrap CI (10,000 draws).
2. Placebo ratios (placebo effect / real effect) with bootstrap CIs, computed per draw with the same seed and
   user multiplicities for real and placebo runs (same users and seeds in both).
3. Violation rate of every global weight alpha (own, C_b, R_tau), real and placebo references.
4. Anchor lists (random, semantic-only) under R_ID from the archived Part A tables.

Usage: python extra_stats.py <gate_variants_dir> <kuairand_placebo_dir> <out_dir>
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
RUNS = {
    "kuairec": {"real": G / "results_robust_kuairec_v1/rid/seeds",
                "perm": G / "results_placebo_kuairec_v1/perm/seeds", "gauss": G / "results_placebo_kuairec_v1/gauss/seeds"},
    "kuairand": {"real": G / "results_robust_kuairand_v1/rid/seeds", "perm": PK / "perm/seeds", "gauss": PK / "gauss/seeds"},
}
ANCHORS = {"kuairec": G / "results_dense_kuairec_v1/full/partA_arm_table.csv",
           "kuairand": G / "results_dense_kuairand_v1/partA_arm_table.csv"}


def load(d):
    return pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(d / "seed_*.csv.gz")))], ignore_index=True)


def wide(rows, arm, m, seeds, users):
    s = rows[rows.arm == arm].set_index(["seed", "user_id"])[m]
    return s.reindex(pd.MultiIndex.from_product([seeds, users], names=["seed", "user_id"])).to_numpy(float).reshape(len(seeds), len(users))


def weights(H, n, rng):
    return rng.multinomial(H, np.full(H, 1.0 / H)), rng.multinomial(n, np.full(n, 1.0 / n))


def wmean(mat, W, V):
    mask = np.isfinite(mat)
    w = np.outer(W, V) * mask
    return float((w * np.where(mask, mat, 0)).sum() / w.sum())


def summarise(point, draws):
    lo, hi = np.nanquantile(draws, [0.025, 0.975])
    return {"effect": point, "ci_low": float(lo), "ci_high": float(hi)}


rows_out, ratio_out, viol_out = [], [], []
for ds, runs in RUNS.items():
    data = {k: load(v) for k, v in runs.items()}
    seeds = sorted(data["real"].seed.unique())
    users = sorted(set(data["real"].user_id.unique()))
    H, n = len(seeds), len(users)
    # --- 1. decomposition (own-score criterion), real and placebo
    for run, rows in data.items():
        bc = wide(rows, "BC", "own", seeds, users); pu = wide(rows, "PU", "own", seeds, users)
        for comp in ("G-conf", "G-acc"):
            g = wide(rows, comp, "own", seeds, users)
            mats = {"PU-G": pu - g, "A_excess_removed": np.clip(g - bc, 0, None),
                    "B_G_slack_below_BC": np.clip(bc - g, 0, None), "C_gate_slack_below_BC": bc - pu}
            rng = np.random.default_rng(20261211)
            pts = {k: wmean(v, np.ones(H), np.ones(n)) for k, v in mats.items()}
            dr = {k: np.empty(N_DRAWS) for k in mats}
            for b in range(N_DRAWS):
                W, V = weights(H, n, rng)
                for k, v in mats.items():
                    dr[k][b] = wmean(v, W, V)
            for k in mats:
                rows_out.append({"dataset": ds, "reference": run, "comparator": comp, "component": k, **summarise(pts[k], dr[k])})
            rows_out.append({"dataset": ds, "reference": run, "comparator": comp, "component": "share_A_of_|PU-G|",
                             **summarise(pts["A_excess_removed"] / abs(pts["PU-G"]), dr["A_excess_removed"] / np.abs(dr["PU-G"]))})
    # --- 2. placebo ratios with joint bootstrap
    for comp in ("G-conf", "G-acc"):
        for m in ("own", "c_b", "r_tau", "ndcg@10"):
            real = wide(data["real"], "PU", m, seeds, users) - wide(data["real"], comp, m, seeds, users)
            for kind in ("perm", "gauss"):
                plc = wide(data[kind], "PU", m, seeds, users) - wide(data[kind], comp, m, seeds, users)
                rng = np.random.default_rng(20261212)
                rd, pdr = np.empty(N_DRAWS), np.empty(N_DRAWS)
                for b in range(N_DRAWS):
                    W, V = weights(H, n, rng)
                    rd[b], pdr[b] = wmean(real, W, V), wmean(plc, W, V)
                rp, pp = wmean(real, np.ones(H), np.ones(n)), wmean(plc, np.ones(H), np.ones(n))
                rlo, rhi = np.quantile(rd, [0.025, 0.975])
                ratio = summarise(pp / rp, pdr / rd)
                ratio_out.append({"dataset": ds, "comparator": comp, "measure": m, "placebo": kind,
                                  "real_effect": rp, "real_ci_low": float(rlo), "real_ci_high": float(rhi),
                                  "real_excludes_0": bool(rhi < 0 or rlo > 0), "placebo_effect": pp,
                                  "ratio": ratio["effect"], "ratio_ci_low": ratio["ci_low"], "ratio_ci_high": ratio["ci_high"]})
    # --- 3. violation rate of each global weight
    for run, rows in data.items():
        g = rows[rows.arm.str.startswith("G-grid@")].copy()
        g["alpha"] = g.arm.str.slice(7).astype(float)
        v = g.groupby("alpha")[["viol_own", "viol_c_b", "viol_r_tau"]].mean().reset_index()
        v.insert(0, "reference", run); v.insert(0, "dataset", ds)
        viol_out.append(v)
    print(ds, "done", flush=True)

pd.DataFrame(rows_out).to_csv(OUT / "decomposition.csv", index=False)
pd.DataFrame(ratio_out).to_csv(OUT / "placebo_ratios.csv", index=False)
pd.concat(viol_out).to_csv(OUT / "violation_by_alpha.csv", index=False)
anc = []
for ds, p in ANCHORS.items():
    t = pd.read_csv(p)
    t = t[t.arm.str.startswith("ANCHOR/")][["arm", "c_score_mean", "c_rank_mean", "r_tau_mean", "s_abs_mean"]]
    t.insert(0, "dataset", ds); anc.append(t)
pd.concat(anc).to_csv(OUT / "anchors_rid.csv", index=False)
print("written", OUT)
