"""Cross-evaluation of placebo-gated policies under the real reference (exploratory; added after v5 review).

For each placebo (perm, gauss) take the per-user alpha that PU, G-conf and G-acc chose under the placebo
reference, and look up the same user's metrics at that alpha in the real-R_ID run (G-grid@alpha rows).
This scores the placebo-selected lists under R_ID without rerunning any model: BC/IQL scores and the
alpha grid are identical across runs (replay-verified), so the list at a given (seed, user, alpha) is the same.

Usage: python cross_eval.py <real_seeds_dir> <placebo_results_dir> <out_dir>
"""
import sys, glob, json
from pathlib import Path
import numpy as np
import pandas as pd
import robust_criterion as rc

real_dir, plc_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
out_dir.mkdir(parents=True, exist_ok=True)
MEAS = ["ndcg@10", "own", "c_b", "r_tau", "viol_own", "viol_c_b", "viol_r_tau"]


def load(d):
    return pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(d / "seed_*.csv.gz")))], ignore_index=True)


real = load(real_dir)
grid = real[real.arm.str.startswith("G-grid@")].copy()
grid["a"] = grid.arm.str.slice(7).astype(float).round(2)
grid = grid.set_index(["seed", "user_id", "a"])
real_arms = real[real.arm.isin(["PU", "G-conf", "G-acc", "BC", "IQL"])]

FAM = ((("PU", "G-conf"), ("own", "c_b", "r_tau", "ndcg@10")), (("PU", "G-acc"), ("own", "c_b", "r_tau", "ndcg@10")),
       (("PU", "PU-real"), ("own", "c_b", "r_tau", "ndcg@10")))
report = {}
for kind in ("perm", "gauss"):
    plc = load(plc_dir / kind / "seeds")
    frames = []
    for arm in ("PU", "G-conf", "G-acc"):
        p = plc[plc.arm == arm][["seed", "user_id", "alpha"]].copy()
        p["a"] = p.alpha.fillna(0.0).round(2)
        x = grid.reindex(pd.MultiIndex.from_frame(p[["seed", "user_id", "a"]])).reset_index()
        assert x["ndcg@10"].notna().all(), (kind, arm, "missing grid rows")
        x["arm"] = arm
        frames.append(x)
    pr = real_arms[real_arms.arm == "PU"].copy(); pr["arm"] = "PU-real"
    rows = pd.concat(frames + [pr], ignore_index=True)
    summ = rows.groupby("arm")[[m for m in MEAS if m in rows.columns]].mean()
    con = rc.contrasts(rows, FAM, n_draws=10_000)
    summ.to_csv(out_dir / f"{kind}_cross_summary.csv"); con.to_csv(out_dir / f"{kind}_cross_contrasts.csv", index=False)
    report[kind] = {"summary": summ.round(4).to_dict(orient="index"),
                    "contrasts": con[["contrast", "measure", "effect", "ci_low", "ci_high", "holm_tail"]].round(5).to_dict(orient="records")}
    print("==", kind); print(summ.round(4).to_string()); print(con[["contrast", "measure", "effect", "ci_low", "ci_high"]].round(4).to_string())

# null violation rates of global weights (descriptive)
for kind in ("perm", "gauss"):
    s = pd.read_csv(plc_dir / kind / "arm_summary.csv").set_index("arm")
    report[kind]["violation_own_under_placebo"] = {a: float(s.loc[a, "viol_own_mean"]) for a in ("G-conf", "G-acc", "G-grid@0.05", "PU")}
json.dump(report, open(out_dir / "cross_eval.json", "w"), indent=1, default=float)
