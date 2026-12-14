"""Validation-selected re-ranker (Cal-val), requested by independent review v7 (M5).

Rule, stated before looking at test values: per seed, choose the lambda on the fine grid that minimises
validation R_tau among lambdas whose validation NDCG@10 is at least the gate's (PU) validation NDCG@10.
The test rows of that lambda (Cal-grid@lambda, already computed by the comparators run) form the arm Cal-val,
compared with PU on the test split (shared-user bootstrap, 10,000 draws, Holm within dataset).

Usage: python cal_validation.py <seeds_dir> <out_csv>
"""
import sys, glob, json
import numpy as np
import pandas as pd
import gate_variants as gv
import robust_criterion as rc

seeds_dir, out = sys.argv[1], sys.argv[2]
FG = list(gv.FINE_GRID)
frames, sel = [], {}
for js in sorted(glob.glob(seeds_dir + "/seed_*.json")):
    meta = json.load(open(js))
    s = int(meta["seed"])
    ndcg, rtau = np.array(meta["cal_val_ndcg"]), np.array(meta["cal_val_rtau"])
    ok = [j for j in range(len(FG)) if ndcg[j] >= meta["pu_val_ndcg"] - 1e-12]
    j = min(ok, key=lambda j: (rtau[j], FG[j])) if ok else int(np.argmax(ndcg))
    lam = FG[j]
    sel[s] = lam
    rows = pd.read_csv(js.replace(".json", ".csv.gz"))
    keep = rows[rows.arm.isin(["PU", f"Cal-grid@{lam:.2f}"])].copy()
    keep.loc[keep.arm.str.startswith("Cal-grid@"), "arm"] = "Cal-val"
    frames.append(keep)
rows = pd.concat(frames, ignore_index=True)
rows = rows.rename(columns={"avg_conflict": "own", "violation": "viol_own"})
MEAS = ("ndcg@10", "own", "c_b", "r_tau")
con = rc.contrasts(rows, ((("Cal-val", "PU"), MEAS),), n_draws=10_000)
summ = rows.groupby("arm")[[m for m in MEAS + ("c_q", "viol_own", "viol_r_tau", "viol_c_b") if m in rows.columns]].mean()
con.to_csv(out, index=False)
summ.to_csv(out.replace(".csv", "_summary.csv"))
json.dump({"selected_lambda": sel}, open(out.replace(".csv", "_lambda.json"), "w"), indent=1)
print("lambda", sel); print(summ.round(4).to_string()); print(con.round(4).to_string())
