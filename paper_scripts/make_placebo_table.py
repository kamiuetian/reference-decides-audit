"""Builds placebo_table.tex from the KuaiRec and KuaiRand placebo runs and the real R_ID contrasts."""
import pandas as pd

G = "D:/PHD/SALSARec/gate_variants_20261207/"
P = G + "repo/experiments/placebo/"
SRC = {
    "KuaiRec": (G + "results_robust_kuairec_v1/rid/placebo_real_contrasts.csv",
                G + "results_placebo_kuairec_v1/perm/primary_contrasts.csv",
                G + "results_placebo_kuairec_v1/gauss/primary_contrasts.csv"),
    "KuaiRand": (P + "results_kuairand/real_rid_contrasts.csv",
                 P + "results_kuairand/perm/primary_contrasts.csv",
                 P + "results_kuairand/gauss/primary_contrasts.csv"),
}


def f3(x):
    return f"{x + (5e-9 if x >= 0 else -5e-9):+.3f}"


def f4(x):
    return f"{x + (5e-11 if x >= 0 else -5e-11):+.4f}"


def cell(df, c, m):
    r = df[(df.contrast == c) & (df.measure == m)].iloc[0]
    f = f4 if m == "ndcg@10" else f3
    g = lambda v: f(v).replace("-", "$-$").replace("+", "$+$")
    return f"{g(r.effect)} [{g(r.ci_low)}, {g(r.ci_high)}]", float(r.effect)


MN = {"own": "Own-score", "c_b": "$C_b$", "r_tau": "$R_\\tau$", "ndcg@10": "NDCG@10"}
lines = []
for ds, (rp, pp, gp) in SRC.items():
    real, perm, gauss = pd.read_csv(rp), pd.read_csv(pp), pd.read_csv(gp)
    lines.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\emph{{{ds}}}}} \\\\")
    for c, cname in (("PU - G-conf", "PU $-$ G-conf"), ("PU - G-acc", "PU $-$ G-acc")):
        for m in ("own", "c_b", "r_tau", "ndcg@10"):
            rs, re_ = cell(real, c, m)
            ps, pe = cell(perm, c, m)
            gs, ge = cell(gauss, c, m)
            ratio = "--" if m == "ndcg@10" else f"{pe / re_:.2f} / {ge / re_:.2f}".replace("-", "$-$")
            lines.append(f"{cname} & {MN[m]} & {rs} & {ps} & {gs} & {ratio} \\\\")
        lines.append("\\midrule")
lines = lines[:-1]

tex = r"""\begin{table*}[!t]
\centering
\caption{Placebo references (ten seeds per dataset). The full pipeline, including validation of $\alpha_{\max}$ and the global weights, was rerun with the $R_{\mathrm{ID}}$ item embeddings randomly permuted across items (Permuted) or replaced by Gaussian noise (Gaussian). Differences with 95\% shared-user bootstrap intervals (10,000 draws); each column measures conflict under its own reference. Ratio: placebo effect divided by the real-reference effect; ratios are only informative where the real effect is clearly negative. BC and IQL accuracy replayed the archived values ($\le10^{-9}$).}
\label{tab:placebo}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}llcccc@{}}
\toprule
Contrast & Measure & Real $R_{\mathrm{ID}}$ & Permuted & Gaussian & Ratio (P / G) \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
open("placebo_table_autogen.tex", "w", encoding="utf-8").write(tex)
print(tex)
