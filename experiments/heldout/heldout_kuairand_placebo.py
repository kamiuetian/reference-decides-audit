"""Exploratory follow-up to L2a (EXPERIMENT_PLAN_heldout.md): the KuaiRand placebo run became available
after the plan was committed, so the R_ID gate's lists are also compared under R_tag with the lists chosen by
the gates run on the permuted and Gaussian placebo references. Not part of the pre-specified family.

Usage: python heldout_kuairand_placebo.py <gate_variants_dir> <kuairand_placebo_dir> <out_dir>
"""
import sys, glob, json
from pathlib import Path
import pandas as pd
import robust_criterion as rc

G, PLC, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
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


rid = load(G / "results_robust_kuairand_v1/rid/seeds")
g_tag = grid_of(load(G / "results_robust_kuairand_v1/tag/seeds"))
rows = [score(rid, "PU", g_tag, "PU"), score(rid, "G-acc", g_tag, "G-acc")]
for kind in ("perm", "gauss"):
    rows.append(score(load(PLC / kind / "seeds"), "PU", g_tag, f"PU-{kind}"))
rows = pd.concat(rows, ignore_index=True)
MEAS = ("own", "c_b", "r_tau", "ndcg@10")
fam = tuple(((("PU", c), MEAS)) for c in ("G-acc", "PU-perm", "PU-gauss"))
con = rc.contrasts(rows, fam, n_draws=10_000)
con.to_csv(OUT / "L2_kuairand_rid_gate_vs_placebo_under_tag.csv", index=False)
summ = rows.groupby("arm")[[m for m in MEAS if m in rows.columns]].mean()
summ.to_csv(OUT / "L2_kuairand_placebo_summary.csv")
print(summ.round(4).to_string())
print(con[["contrast", "measure", "effect", "ci_low", "ci_high", "holm_tail"]].round(4).to_string())
json.dump({"summary": summ.to_dict(orient="index"), "contrasts": con.to_dict(orient="records")},
          open(OUT / "L2_kuairand_placebo.json", "w"), indent=1, default=float)
