"""Builds heldout_table.tex from the pre-specified held-out outcome study (KuaiRec, Kaggle part)."""
import json
import sys

import pandas as pd

R = "D:/PHD/SALSARec/gate_variants_20261207/repo/experiments/heldout/results_kaggle/"
dec = json.load(open(R + "K_decision.json"))
sec = pd.read_csv(R + "K_secondary_contrasts.csv")
out = sys.argv[1] if len(sys.argv) > 1 else "heldout_table_autogen.tex"


def fmt(x, d):
    s = f"{x + (5 * 10 ** -(d + 5) if x >= 0 else -5 * 10 ** -(d + 5)):+.{d}f}"
    return s.replace("-", "$-$").replace("+", "$+$")


def cell(eff, lo, hi, d, p=None):
    s = f"{fmt(eff, d)} [{fmt(lo, d)}, {fmt(hi, d)}]"
    if p is not None:
        s += f"; {p:.3f}" if p >= 0.001 else "; $<$0.001"
    return s


COMP = (("G-acc", "PU $-$ G-acc"), ("PU-perm", "PU $-$ PU-perm"), ("PU-gauss", "PU $-$ PU-gauss"))
# primary: neg_* measures were negated for testing; report raw differences (higher is better for K1, K2)
PRIM = (("neg_strict_ndcg", -1, 4), ("neg_liked_share", -1, 3), ("bgezh_r_tau", 1, 3))
rows = []
for c, cname in COMP:
    cells = []
    for m, sign, d in PRIM:
        e = dec["outcomes"][m]["by_comparison"][c]
        lo, hi = e["ci"]
        if sign < 0:
            lo, hi = -hi, -lo
        cells.append(cell(sign * e["effect"], lo, hi, d, e["holm_p"]))
    rows.append(f"{cname} & " + " & ".join(cells) + " \\\\")
verdict = " & ".join("supported" if dec["outcomes"][m]["supported"] else "not supported" for m, _, _ in PRIM)
rows.append("\\midrule")
rows.append(f"Pre-specified verdict & {verdict} \\\\")

SEC = (("bgezh_own", 3), ("bgezh_c_b", 3), ("mml12_r_tau", 3))
srows = []
for c, cname in COMP:
    cells = []
    for m, d in SEC:
        r = sec[(sec.contrast == f"PU - {c}") & (sec.measure == m)].iloc[0]
        cells.append(cell(r.effect, r.ci_low, r.ci_high, d))
    srows.append(f"{cname} & " + " & ".join(cells) + " \\\\")

g = dec["ndcg_guard"]
tex = r"""\begin{table*}[!t]
\centering
\caption{Held-out outcomes (KuaiRec, ten seeds; pre-specified). Lists chosen by the $R_{\mathrm{ID}}$ gate (PU), the accuracy-matched global weight (G-acc), and the gates run on the permuted and Gaussian placebo references are scored on outcomes no arm selects on. Upper block: PU minus comparator with 95\% shared-user bootstrap intervals (10,000 draws) and Holm-adjusted $p$ over the ten primary contrasts (these nine and the KuaiRand $R_{\mathrm{tag}}$ contrast). Strict NDCG and liked share: higher is better; $R_\tau$: lower is better. Lower block (secondary, unadjusted intervals): other measures under the held-out caption references. NDCG@10 guard: PU $-$ G-acc """ + fmt(g["diff"], 4) + r""" (lower bound """ + fmt(g["ci_low"], 4) + r""", limit """ + fmt(g["limit"], 4) + r""").}
\label{tab:heldout}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lccc@{}}
\toprule
Contrast & K1: strict NDCG@10 & K2: liked share (small matrix) & K3: $R_\tau$, bge captions \\
\midrule
""" + "\n".join(rows) + r"""
\midrule
 & Own-score, bge captions & $C_b$, bge captions & $R_\tau$, multilingual captions \\
\midrule
""" + "\n".join(srows) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
open(out, "w", encoding="utf-8").write(tex)
print(tex)
