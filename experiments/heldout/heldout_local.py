"""Held-out outcomes, local part (L1, L2a, L2b). Plan: EXPERIMENT_PLAN_heldout.md.

Usage: python heldout_local.py <gate_variants_dir> <out_dir>
"""
import sys, glob, json
from pathlib import Path
import numpy as np
import pandas as pd
import robust_criterion as rc

G, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)


def load(d):
    fs = sorted(glob.glob(str(Path(d) / "seed_*.csv.gz")))
    assert len(fs) == 10, (d, len(fs))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)


def grid_of(rows):
    g = rows[rows.arm.str.startswith("G-grid@")].copy()
    g["a"] = g.arm.str.slice(7).astype(float).round(2)
    return g.set_index(["seed", "user_id", "a"])


def score(choice_rows, arm, grid, label):
    p = choice_rows[choice_rows.arm == arm][["seed", "user_id", "alpha"]].copy()
    p["a"] = p.alpha.fillna(0.0).round(2)
    x = grid.reindex(pd.MultiIndex.from_frame(p[["seed", "user_id", "a"]])).reset_index()
    assert x["ndcg@10"].notna().all(), (label, "missing grid rows")
    x["arm"] = label
    return x


report = {}

# ---------------- L1: KuaiRec KL calibration vs placebo gates
real = load(G / "results_robust_kuairec_v1/rid/seeds")
rg = grid_of(real)
rows = [score(real, a, rg, a) for a in ("PU", "G-acc", "G-conf", "BC")]
for k in ("perm", "gauss"):
    rows.append(score(load(G / f"results_placebo_kuairec_v1/{k}/seeds"), "PU", rg, f"PU-{k}"))
L1 = pd.concat(rows, ignore_index=True)
fam = tuple(((("PU", c), ("kl", "ndcg@10"))) for c in ("PU-perm", "PU-gauss", "G-acc", "G-conf"))
c1 = rc.contrasts(L1, fam, n_draws=10_000)
c1.to_csv(OUT / "L1_kuairec_kl.csv", index=False)
report["L1"] = {"means": L1.groupby("arm")[["kl", "ndcg@10"]].mean().round(5).to_dict(orient="index"),
                "contrasts": c1.round(5).to_dict(orient="records")}
print("== L1"); print(L1.groupby("arm")[["kl", "ndcg@10"]].mean().round(4)); print(c1.round(4).to_string())

# ---------------- L2: KuaiRand cross-reference
rid = load(G / "results_robust_kuairand_v1/rid/seeds")
tag = load(G / "results_robust_kuairand_v1/tag/seeds")
g_rid, g_tag = grid_of(rid), grid_of(tag)
common = g_rid.index.intersection(g_tag.index)
dmax = float(np.nanmax(np.abs(g_rid.loc[common, "ndcg@10"].values - g_tag.loc[common, "ndcg@10"].values)))
print("integrity max |ndcg rid - tag| =", dmax)
assert dmax < 1e-9
report["integrity_kuairand_ndcg_maxdiff"] = dmax

MEAS = ("own", "c_b", "r_tau", "ndcg@10")
# L2a / L2b forward: R_ID-gated lists scored under R_tag
fwd = pd.concat([score(rid, a, g_tag, a) for a in ("PU", "G-acc", "G-conf", "BC")]
                + [score(tag, "PU", g_tag, "PU-tag")], ignore_index=True)
cf = rc.contrasts(fwd, ((("PU", "G-acc"), MEAS), (("PU", "G-conf"), MEAS), (("PU", "PU-tag"), MEAS)), n_draws=10_000)
cf.to_csv(OUT / "L2_kuairand_rid_gate_under_tag.csv", index=False)
# reverse: R_tag-gated lists scored under R_ID
rev = pd.concat([score(tag, a, g_rid, a) for a in ("PU", "G-acc", "G-conf", "BC")]
                + [score(rid, "PU", g_rid, "PU-rid")], ignore_index=True)
cr = rc.contrasts(rev, ((("PU", "G-acc"), MEAS), (("PU", "G-conf"), MEAS), (("PU", "PU-rid"), MEAS)), n_draws=10_000)
cr.to_csv(OUT / "L2_kuairand_tag_gate_under_rid.csv", index=False)
mcols = ["own", "c_b", "r_tau", "ndcg@10", "viol_own", "viol_c_b", "viol_r_tau"]
report["L2_forward"] = {"means": fwd.groupby("arm")[mcols].mean().round(5).to_dict(orient="index"),
                        "contrasts": cf.round(5).to_dict(orient="records")}
report["L2_reverse"] = {"means": rev.groupby("arm")[mcols].mean().round(5).to_dict(orient="index"),
                        "contrasts": cr.round(5).to_dict(orient="records")}
print("== L2 forward (R_ID gate under R_tag)"); print(fwd.groupby("arm")[mcols].mean().round(4)); print(cf.round(4).to_string())
print("== L2 reverse (R_tag gate under R_ID)"); print(rev.groupby("arm")[mcols].mean().round(4)); print(cr.round(4).to_string())

# L2a decision (primary, partial at most): PU vs G-acc on r_tau under R_tag, NDCG guard
r = cf[(cf.contrast == "PU - G-acc") & (cf.measure == "r_tau")].iloc[0]
nd = cf[(cf.contrast == "PU - G-acc") & (cf.measure == "ndcg@10")].iloc[0]
gacc = float(fwd[fwd.arm == "G-acc"]["ndcg@10"].mean())
report["L2a_decision"] = {
    "effect": float(r.effect), "ci": [float(r.ci_low), float(r.ci_high)], "p_raw_tail": float(r["tail"]),
    "ndcg_diff_lower": float(nd.ci_low), "ndcg_guard": float(-0.01 * gacc),
    "note": "Holm across the primary family is applied after the Kaggle part; reported raw here.",
    "partly_supported_if_holm_ok": bool(r.ci_high < 0 and nd.ci_low >= -0.01 * gacc)}
print("L2a", report["L2a_decision"])
json.dump(report, open(OUT / "heldout_local.json", "w"), indent=1, default=float)
