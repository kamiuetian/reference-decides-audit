"""Supplement table for the self-applied checks (review v9): placebo null for RQ1 and constant-list shares.

Reads repo/experiments/review_v9/results/{rq1_placebo_null.csv, constant_list_share.csv}.
Usage: python make_v9_tables.py
"""
from pathlib import Path

import pandas as pd

R = Path(r"D:\PHD\SALSARec\gate_variants_20261207\repo\experiments\review_v9\results")
d = pd.read_csv(R / "rq1_placebo_null.csv")
c = pd.read_csv(R / "constant_list_share.csv")

NAME = {"real": r"$R_{\mathrm{ID}}$", "tag": r"$R_{\mathrm{tag}}$", "perm": "Permuted", "gauss": "Gaussian",
        "real-perm": r"$R_{\mathrm{ID}}-$ permuted", "real-gauss": r"$R_{\mathrm{ID}}-$ Gaussian",
        "tag-perm": r"$R_{\mathrm{tag}}-$ permuted", "tag-gauss": r"$R_{\mathrm{tag}}-$ Gaussian"}


def cell(r):
    return f"${r.effect:+.4f}$ [${r.ci_low:+.4f}$, ${r.ci_high:+.4f}$]"


lines = [r"\begin{table*}[!t]", r"\centering",
         r"\caption{Placebo null for RQ1 (exploratory; rule fixed before computing). EV $-$ BC under the real reference and under the permuted and Gaussian placebo references, scored on each run's own reference, and the real-minus-placebo differences. EV is the $\alpha=1$ endpoint of each run's mixture grid (KuaiRec $R_{\mathrm{ID}}$ Conf $+0.0130$, against $+0.0132$ for the replayed EV lists of the main text's RQ1 table). The placebos permute or replace the $R_{\mathrm{ID}}$ embeddings; for $R_{\mathrm{tag}}$ they serve as generic random references. Shared seed-and-user bootstrap, 10,000 draws, with the same multiplicities for every run. Near-null rule (Check~4): a reference is informative for a contrast if, on at least two of the three measures, the real-minus-placebo difference excludes zero and is at least a quarter of the real effect for both placebos; the significance-only version used when this study was planned gives the same verdicts here (S16).}",
         r"\label{tab:rq1placebo}", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{@{}llccc@{}}", r"\toprule",
         r"Data & Reference / difference & Conf & $C_b$ & $R_\tau$ \\", r"\midrule"]
for ds, label in (("kuairec", "KuaiRec"), ("kuairand", "KuaiRand")):
    sub = d[d.dataset == ds]
    order = ["real", "tag", "perm", "gauss", "real-perm", "real-gauss", "tag-perm", "tag-gauss"]
    first = True
    for run in order:
        s = sub[sub.run == run].set_index("measure")
        if s.empty:
            continue
        if run == "real-perm":
            lines.append(r"\cmidrule(l){2-5}")
        row = [label if first else "", NAME[run]] + [cell(s.loc[m]) for m in ("own", "c_b", "r_tau")]
        lines.append(" & ".join(row) + r" \\")
        first = False
    lines.append(r"\midrule" if ds == "kuairec" else r"\bottomrule")
lines += [r"\end{tabular}", r"\end{table*}"]
Path("rq1_placebo_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

# constant-list share summary for the text
for (ds, ref), g in c.groupby(["dataset", "reference"]):
    print(ds, ref, f"{100 * g.constant_share.min():.2f}-{100 * g.constant_share.max():.2f}%")
print("wrote rq1_placebo_table.tex")

# ---- category-overlap reference R_cat (KuaiRec), pre-specified (EXPERIMENT_PLAN_cat_reference.md)
CR = Path(r"D:\PHD\SALSARec\gate_variants_20261207\repo\experiments\cat_reference\results")
allr = pd.read_csv(CR / "cat_contrasts_vs_other_references.csv")
sub = pd.read_csv(CR / "cat_informative_subset.csv")
CN = {"EV-BC": r"EV $-$ BC", "PU-G-conf": r"Gate $-$ G-conf", "PU-G-acc": r"Gate $-$ G-acc",
      "Gate-G-conf": r"Gate $-$ G-conf", "Gate-G-acc": r"Gate $-$ G-acc"}
L = [r"\begin{table*}[!t]", r"\centering",
     r"\caption{KuaiRec under the category-overlap reference $R_{\mathrm{cat}}$ (pre-specified): multi-hot vectors of each item's KuaiRec category IDs, so that $a$ is the cosine overlap between the item's categories and the user's recent category profile, with no language model. Full pipeline rerun with the same frozen models, seeds, pools and validation rules; under $R_{\mathrm{cat}}$ the conflict-matched global weight selects $\alpha=0$ on every seed, so G-conf $=$ BC. $R_{\mathrm{cat}}$ is constant within 5.9--12.1\% of lists (a partial coverage failure), so the lower block repeats the contrasts on the user--seed pairs where it is non-constant for both arms (86\%). $R_{\mathrm{ID}}$ rows for comparison. BC's mean Conf under $R_{\mathrm{cat}}$ is 0.401. Shared seed-and-user bootstrap, 10,000 draws.}",
     r"\label{tab:catref}", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}llccc@{}}", r"\toprule",
     r"Reference & Contrast & Conf & $C_b$ & $R_\tau$ \\", r"\midrule"]
for run, lab in (("cat", r"$R_{\mathrm{cat}}$"), ("real", r"$R_{\mathrm{ID}}$")):
    first = True
    for c in ("EV-BC", "PU-G-conf", "PU-G-acc"):
        s = allr[(allr.run == run) & (allr.contrast == c)].set_index("measure")
        L.append(" & ".join([lab if first else "", CN[c]] + [cell(s.loc[m]) for m in ("own", "c_b", "r_tau")]) + r" \\")
        first = False
    L.append(r"\midrule")
first = True
for c in ("EV-BC", "Gate-G-conf", "Gate-G-acc"):
    s = sub[sub.contrast == c].set_index("measure")
    L.append(" & ".join([r"$R_{\mathrm{cat}}$, informative lists" if first else "", CN[c]] + [cell(s.loc[m]) for m in ("own", "c_b", "r_tau")]) + r" \\")
    first = False
L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
Path("catref_table.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
print("wrote catref_table.tex")
