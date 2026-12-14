"""Fig. 2: EV - BC on KuaiRec under every item-complete reference and history state, on all three conflict measures,
with 95% shared seed-and-user bootstrap intervals. Reads repo/experiments/rq1_rescore/results/rescore_contrasts.csv.
Usage: python make_headline_fig.py
"""
from pathlib import Path

import pandas as pd

R = Path(r"D:\PHD\SALSARec\gate_variants_20261207\repo\experiments\rq1_rescore\results")
c = pd.read_csv(R / "rescore_contrasts.csv")
c = c[c.contrast == "EV - BC"]
ROWS = [("rid", r"$R_{\mathrm{ID}}$, pipeline"), ("rid_ts", r"$R_{\mathrm{ID}}$, test start"),
        ("cat", r"$R_{\mathrm{cat}}$, pipeline"), ("cat_ts", r"$R_{\mathrm{cat}}$, test start"),
        ("mml12", r"$R_{\mathrm{text\text{-}ml}}$, pipeline"), ("mml12_ts", r"$R_{\mathrm{text\text{-}ml}}$, test start"),
        ("bgezh", r"$R_{\mathrm{text\text{-}bge}}$, pipeline"), ("bgezh_ts", r"$R_{\mathrm{text\text{-}bge}}$, test start")]
MEAS = [("own", "Conf", "salBlue", "*", 0.22), ("c_b", "$C_b$", "salOrange", "square*", 0.0), ("r_tau", r"$R_\tau$", "salPurple", "triangle*", -0.22)]
n = len(ROWS)
ys = {ref: n - k for k, (ref, _) in enumerate(ROWS)}
L = [r"\begin{figure}[!t]", r"\centering", r"\begin{tikzpicture}", r"\begin{axis}[",
     r"  width=6.6cm, height=7.2cm, xmin=-0.034, xmax=0.066, ymin=0.45, ymax=%d.55," % n,
     r"  xlabel={EV $-$ BC (KuaiRec), with 95\% interval}, xlabel style={font=\footnotesize}, tick label style={font=\footnotesize},",
     r"  ytick={%s}," % ",".join(str(ys[r]) for r, _ in ROWS),
     r"  yticklabels={%s}," % ",".join("{" + lab + "}" for _, lab in ROWS),
     r"  scaled x ticks=false, xtick={-0.03,0,0.03,0.06}, xticklabel style={/pgf/number format/fixed,/pgf/number format/precision=2},",
     r"  xmajorgrids, grid style={gray!20}, legend style={font=\scriptsize, at={(0.98,0.02)}, anchor=south east, draw=gray!50},",
     r"  legend cell align=left]"]
for m, name, col, mark, off in MEAS:
    pts = []
    for ref, _ in ROWS:
        r = c[(c.reference == ref) & (c.measure == m)].iloc[0]
        pts.append(f"({r.effect:.5f},{ys[ref] + off:.2f}) += ({r.ci_high - r.effect:.5f},0) -= ({r.effect - r.ci_low:.5f},0)")
    L.append(r"\addplot[only marks, mark=%s, mark size=1.9pt, color=%s, error bars/.cd, x dir=both, x explicit, error bar style={line width=0.7pt}] coordinates {%s};" % (mark, col, " ".join(pts)))
    L.append(r"\addlegendentry{%s}" % name)
L += [r"\draw[black!70] (axis cs:0,0.45) -- (axis cs:0,%d.55);" % n, r"\end{axis}", r"\end{tikzpicture}",
      r"\caption{The conflict effect that the pipeline's evaluation attributed to value learning, EV $-$ BC on KuaiRec, under each item-complete reference and history state, on the three conflict measures (Supplement Table~S17). Under the retrieval-derived reference the Conf effect was $+0.116$ ($+37.6\%$ of BC's level), off this scale; under item-complete references the Conf effect lies between $-3.6\%$ and $+9.2\%$ of BC's level, and only $R_{\mathrm{ID}}$ with the pipeline's state gives one direction on all three measures. On KuaiRand (Table~\ref{tab:rq1}) the effect fell from $+89\%$ to $+48\%$ under the tag reference (exploratory), and $R_{\mathrm{ID}}$ is near-null.}",
      r"\label{fig:headline}", r"\end{figure}"]
Path("fig_headline.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
print("wrote fig_headline.tex")
