"""Supplement table for the RQ1 re-scoring study (EXPERIMENT_PLAN_rq1_rescore.md), and the AG test-start rows.
Reads repo/experiments/rq1_rescore/results/{rescore_contrasts.csv, rescore_arm_means.csv, run_record.json}.
Usage: python make_rescore_table.py
"""
import json
from pathlib import Path

import pandas as pd

R = Path(r"D:\PHD\SALSARec\gate_variants_20261207\repo\experiments\rq1_rescore\results")
c = pd.read_csv(R / "rescore_contrasts.csv")
means = pd.read_csv(R / "rescore_arm_means.csv", header=[0, 1], index_col=0)
REF = [("rid", "$R_{\\mathrm{ID}}$", "pipeline"), ("rid_ts", "$R_{\\mathrm{ID}}$", "test start"),
       ("cat", "$R_{\\mathrm{cat}}$", "pipeline"), ("cat_ts", "$R_{\\mathrm{cat}}$", "test start"),
       ("mml12", "$R_{\\mathrm{text\\text{-}ml}}$", "pipeline"), ("mml12_ts", "$R_{\\mathrm{text\\text{-}ml}}$", "test start"),
       ("bgezh", "$R_{\\mathrm{text\\text{-}bge}}$", "pipeline"), ("bgezh_ts", "$R_{\\mathrm{text\\text{-}bge}}$", "test start"),
       ("perm", "Permuted placebo", "pipeline")]


def v(ref, con, m):
    r = c[(c.reference == ref) & (c.contrast == con) & (c.measure == m)].iloc[0]
    mark = "" if (r.ci_low > 0 or r.ci_high < 0) else "$^{\\circ}$"
    e = 0.0 if abs(r.effect) < 0.0005 else r.effect
    return (f"${e:+.3f}$" if e else "$0.000$") + mark


def direction(ref, con="EV - BC"):
    s = []
    for m in ("own", "c_b", "r_tau"):
        r = c[(c.reference == ref) & (c.contrast == con) & (c.measure == m)].iloc[0]
        s.append(1 if r.ci_low > 0 else (-1 if r.ci_high < 0 else 0))
    return "$+$" if all(x == 1 for x in s) else ("$-$" if all(x == -1 for x in s) else "mixed")


L = [r"\begin{table*}[!t]", r"\centering",
     r"\caption{RQ1 re-scoring on KuaiRec (pre-specified; frozen models, archived lists replayed exactly). Conflict contrasts under each item-complete reference with the pipeline's user state (last three training items) or a test-start state (last three training-plus-validation items). EV $-$ Prior-only isolates the learned values; Retrieval $-$ BC compares the candidate pool ranked by its own score, with no learned model, with BC. Shared seed-and-user bootstrap, 10,000 draws; $^{\circ}$: 95\% interval includes zero. Dir.: sign of the contrast where all three measures agree, otherwise mixed. BC Conf: BC's mean Conf, the base of relative effects.}",
     r"\label{tab:rescore}", r"\scriptsize", r"\setlength{\tabcolsep}{2.6pt}", r"\begin{tabular}{@{}llcccccccccccc@{}}", r"\toprule",
     r" & & & \multicolumn{4}{c}{EV $-$ BC} & \multicolumn{4}{c}{EV $-$ Prior-only} & \multicolumn{3}{c}{Retrieval $-$ BC} \\",
     r"\cmidrule(lr){4-7}\cmidrule(lr){8-11}\cmidrule(l){12-14}",
     r"Reference & State & BC Conf & Conf & $C_b$ & $R_\tau$ & Dir. & Conf & $C_b$ & $R_\tau$ & Dir. & Conf & $C_b$ & $R_\tau$ \\", r"\midrule"]
for ref, name, state in REF:
    bc = float(means.loc[ref, ("own", "BC")])
    cells = [name, state, f"{bc:.3f}"]
    for con in ("EV - BC", "EV - Prior-only"):
        cells += [v(ref, con, m) for m in ("own", "c_b", "r_tau")] + [direction(ref, con)]
    cells += [v(ref, "Retrieval - BC", m) for m in ("own", "c_b", "r_tau")]
    L.append(" & ".join(cells) + " \\\\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
Path("rescore_table.tex").write_text("\n".join(L) + "\n", encoding="utf-8")

ag = json.loads((R / "run_record.json").read_text())["AG_teststart"]
for k, x in ag.items():
    print("AG", k, round(x["auc"], 3), [round(y, 3) for y in x["ci"]], "age_bal", round(x.get("age_balance_auc", float("nan")), 3),
          "pop_bal", round(x.get("pop_balance_auc", float("nan")), 3))
print("wrote rescore_table.tex")
