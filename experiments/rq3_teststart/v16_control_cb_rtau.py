"""Exploratory add-on for Table 6 (REVIEW_v15 M3): C_b and R_tau for the
Table 6 arms and Gate contrasts, from the archived pipeline-state R_ID seeds."""
import json, sys
from pathlib import Path
import pandas as pd
import robust_criterion as rc

out = {}
for ds, d in [("kuairec", "results_robust_kuairec_v1/rid/seeds"), ("kuairand", "results_robust_kuairand_v1/rid/seeds")]:
    arms = ["BC", "G-grid@1.00", "G-conf", "G-acc", "PU"]
    rows = pd.concat([pd.read_csv(f)[lambda x: x.arm.isin(arms)] for f in sorted(Path(d).glob("seed_*.csv.gz"))])
    means = rows.groupby(["arm", "seed"])[["own", "c_b", "r_tau", "ndcg@10"]].mean().groupby("arm").mean()
    fam = [(("PU", b), ("own", "c_b", "r_tau")) for b in ("G-conf", "G-acc", "G-grid@1.00", "BC")]
    con = rc.contrasts(rows, fam)
    out[ds] = {"means": means.to_dict(orient="index"), "contrasts": con.to_dict(orient="records")}
    print(ds); print(means.round(4)); print(con[["contrast", "measure", "effect", "ci_low", "ci_high"]].round(4).to_string())
json.dump(out, open("v16_control_cb_rtau.json", "w"), indent=1)
