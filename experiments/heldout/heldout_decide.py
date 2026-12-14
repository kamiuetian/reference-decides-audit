"""Held-out outcomes, part K analysis and the pre-specified decision (EXPERIMENT_PLAN_heldout.md).

Usage: python heldout_decide.py <gate_variants_dir> <kaggle_results_dir (contains heldout/seed_*.csv.gz)> <out_dir>
"""
import sys, glob, json
from pathlib import Path
import numpy as np
import pandas as pd
import robust_criterion as rc

G, KR, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)


def load(d):
    fs = sorted(glob.glob(str(Path(d) / "seed_*.csv.gz")))
    assert len(fs) == 10, (d, len(fs))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)


grid = load(KR / "heldout")
grid["a"] = grid["a"].round(2)
grid = grid.set_index(["seed", "user_id", "a"])

# integrity: NDCG@10 equals the R_ID run's G-grid values
real = load(G / "results_robust_kuairec_v1/rid/seeds")
rg = real[real.arm.str.startswith("G-grid@")].copy()
rg["a"] = rg.arm.str.slice(7).astype(float).round(2)
rg = rg.set_index(["seed", "user_id", "a"])
common = grid.index.intersection(rg.index)
dmax = float(np.abs(grid.loc[common, "ndcg@10"].values - rg.loc[common, "ndcg@10"].values).max())
print("integrity rows", len(common), "of", len(grid), "max diff", dmax)
assert dmax < 1e-9 and len(common) == len(grid)


def score(choice_rows, arm, label):
    p = choice_rows[choice_rows.arm == arm][["seed", "user_id", "alpha"]].copy()
    p["a"] = p.alpha.fillna(0.0).round(2)
    idx = pd.MultiIndex.from_frame(p[["seed", "user_id", "a"]])
    x = grid.reindex(idx).reset_index()
    x = x[x["ndcg@10"].notna()]  # users without candidates have no grid row
    x["arm"] = label
    return x


arms = [score(real, a, a) for a in ("PU", "G-acc", "G-conf", "BC")]
for k in ("perm", "gauss"):
    arms.append(score(load(G / f"results_placebo_kuairec_v1/{k}/seeds"), "PU", f"PU-{k}"))
rows = pd.concat(arms, ignore_index=True)
# higher-is-better outcomes are negated so that "lower is better" holds for every contrast measure
rows["neg_strict_ndcg"] = -rows["strict_ndcg"]
rows["neg_liked_share"] = -rows["liked_share"]

PRIMARY = ("neg_strict_ndcg", "neg_liked_share", "bgezh_r_tau")
SECOND = ("bgezh_own", "bgezh_c_b", "mml12_r_tau", "mml12_own", "mml12_c_b", "ndcg@10")
comps = ("G-acc", "PU-perm", "PU-gauss")
prim = rc.contrasts(rows, tuple((("PU", c), PRIMARY) for c in comps), n_draws=10_000)
sec = rc.contrasts(rows, tuple((("PU", c), SECOND) for c in comps + ("G-conf",)), n_draws=10_000)
prim.to_csv(OUT / "K_primary_contrasts.csv", index=False)
sec.to_csv(OUT / "K_secondary_contrasts.csv", index=False)

# Holm across the full primary family: K1-K3 x 3 comparisons + L2a (raw tail from the local part)
loc = json.load(open(G / "repo/experiments/heldout/results_local/heldout_local.json"))
tails = [(f"{r.contrast}|{r.measure}", float(r["tail"]), float(r.effect)) for _, r in prim.iterrows()]
tails.append(("L2a PU - G-acc|r_tau(R_tag)", float(loc["L2a_decision"]["p_raw_tail"]), float(loc["L2a_decision"]["effect"])))
m = len(tails)
order = sorted(range(m), key=lambda i: tails[i][1])
holm, run = [0.0] * m, 0.0
for rank, i in enumerate(order):
    run = max(run, min(1.0, (m - rank) * tails[i][1]))
    holm[i] = run
holm_map = {tails[i][0]: holm[i] for i in range(m)}

nd = rc.contrasts(rows, ((("PU", "G-acc"), ("ndcg@10",)),), n_draws=10_000).iloc[0]
gacc = float(rows[rows.arm == "G-acc"]["ndcg@10"].mean())
guard_ok = bool(nd.ci_low >= -0.01 * gacc)
dec = {"ndcg_guard": {"diff": float(nd.effect), "ci_low": float(nd.ci_low), "limit": -0.01 * gacc, "ok": guard_ok}, "outcomes": {}}
for meas in PRIMARY:
    ok = True
    per = {}
    for c in comps:
        r = prim[(prim.contrast == f"PU - {c}") & (prim.measure == meas)].iloc[0]
        h = holm_map[f"PU - {c}|{meas}"]
        better = bool(r.effect < 0 and h < 0.05)
        per[c] = {"effect": float(r.effect), "ci": [float(r.ci_low), float(r.ci_high)], "holm_p": h, "pu_better": better}
        ok &= better
    dec["outcomes"][meas] = {"supported": bool(ok and guard_ok), "by_comparison": per}
l2a_h = holm_map["L2a PU - G-acc|r_tau(R_tag)"]
dec["L2a"] = {"effect": loc["L2a_decision"]["effect"], "holm_p": l2a_h,
              "partly_supported": bool(loc["L2a_decision"]["effect"] < 0 and l2a_h < 0.05 and loc["L2a_decision"]["ndcg_diff_lower"] >= loc["L2a_decision"]["ndcg_guard"])}
dec["method_claim_holds"] = any(v["supported"] for v in dec["outcomes"].values())
dec["n_users_liked_share"] = {a: int(rows[(rows.arm == a)]["liked_share"].notna().sum()) for a in ("PU", "G-acc")}
dec["means"] = rows.groupby("arm")[["ndcg@10", "strict_ndcg", "liked_share", "bgezh_r_tau", "bgezh_own", "bgezh_c_b", "mml12_r_tau"]].mean().round(5).to_dict(orient="index")
json.dump(dec, open(OUT / "K_decision.json", "w"), indent=1, default=float)
print(pd.DataFrame(dec["means"]).T.to_string())
print(prim[["contrast", "measure", "effect", "ci_low", "ci_high"]].round(5).to_string())
print(sec[["contrast", "measure", "effect", "ci_low", "ci_high", "holm_tail"]].round(5).to_string())
print(json.dumps({k: v for k, v in dec.items() if k != "means"}, indent=1, default=float))
