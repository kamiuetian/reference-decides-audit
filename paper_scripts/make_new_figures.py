"""pgfplots figures for the revised paper, in the same style as the frontier figure (fig:frontier):
  fig_excess.tex   - share of user-seed pairs whose list exceeds their own BC list by more than x
  fig_tradeoff.tex - semantic re-ranker lambda sweep vs. the gate: NDCG@10 against R_tau and C_b
Data: comparators study (ten seeds; per-user seed rows and arm summaries).
Run: python make_new_figures.py   (writes the .tex files next to this script)
"""
from pathlib import Path

import numpy as np
import pandas as pd

GV = Path(r"D:/PHD/SALSARec/gate_variants_20261207")
HERE = Path(__file__).resolve().parent
SEEDS_DIR = {"KuaiRec": GV / "results_comparators_kuairec_v1/zipx/seeds",
             "KuaiRand": GV / "results_comparators_kuairand_v1/seeds"}
SUMMARY = {"KuaiRec": GV / "results_comparators_kuairec_v1/zipx/arm_summary.csv",
           "KuaiRand": GV / "results_comparators_kuairand_v1/arm_summary.csv"}
B = "\\"

AXIS_STYLE = (r"grid=major, grid style={gray!20}, tick label style={font=\footnotesize}, label style={font=\footnotesize}, "
              r"title style={font=\small\bfseries}, scaled y ticks=false, scaled x ticks=false, "
              r"yticklabel style={/pgf/number format/fixed,/pgf/number format/precision=3}, "
              r"xticklabel style={/pgf/number format/fixed,/pgf/number format/precision=2}")
CURVES = [  # arm, legend, pgf style
    ("PU", r"Per-user gate (PU)", r"very thick, color=salBlue"),
    ("PU-bin", r"Binary fallback", r"very thick, densely dotted, color=salGreen"),
    ("G-conf", r"G-conf", r"thick, dashed, color=salOrange"),
    ("G-acc", r"G-acc", r"thick, dashdotted, color=salPurple"),
]


def coords(xs, ys, nd=4):
    return "".join(f"({x:.{nd}f},{y:.{nd}f})" for x, y in zip(xs, ys))


def load_rows(ds):
    cols = ["seed", "arm", "user_id", "avg_conflict", "bc_avg_conflict", "r_tau"]
    d = pd.concat([pd.read_csv(p, usecols=cols) for p in sorted(SEEDS_DIR[ds].glob("seed_*.csv.gz"))], ignore_index=True)
    assert d.seed.nunique() == 10, (ds, d.seed.nunique())
    d = d[d.arm.isin([a for a, _, _ in CURVES] + ["BC"])]
    bc = d[d.arm == "BC"][["seed", "user_id", "r_tau"]].rename(columns={"r_tau": "bc_r_tau"})
    d = d[d.arm != "BC"].merge(bc, on=["seed", "user_id"], how="left")
    d["ex_own"] = d["avg_conflict"] - d["bc_avg_conflict"]
    d["ex_rtau"] = d["r_tau"] - d["bc_r_tau"]
    return d


def fig_excess():
    grid = np.round(np.arange(0, 0.3001, 0.005), 4)
    panels = []
    checks = []
    for ds in ("KuaiRec", "KuaiRand"):
        d = load_rows(ds)
        for col, title in (("ex_own", "own-score conflict"), ("ex_rtau", r"$R_\tau$")):
            lines = []
            for arm, lab, sty in CURVES:
                x = d.loc[d.arm == arm, col].to_numpy(float)
                x = x[np.isfinite(x)]
                y = [(x > t + 1e-12).mean() * 100 for t in grid]
                checks.append((ds, col, arm, round(y[0], 1)))
                leg = lab + (" ($=$ IQL)" if ds == "KuaiRand" and arm == "G-conf" else "")
                lines.append(rf"\addplot[{sty}] coordinates {{{coords(grid, y, 3)}}};" +
                             (rf"\addlegendentry{{{leg}}}" if (ds, col) == ("KuaiRec", "ex_own") else ""))
            panels.append((f"({chr(97 + len(panels))}) {ds}, {title}", lines))
    out = [r"\begin{figure*}[!t]", r"\centering", r"\begin{tikzpicture}",
           r"\begin{groupplot}[group style={group size=2 by 2, horizontal sep=1.6cm, vertical sep=1.0cm},",
           r"  width=0.46\textwidth, height=4.3cm, xmin=0, xmax=0.30, ymin=0, ymax=60,",
           r"  ylabel={Users above $x$ (\%)},",
           "  " + AXIS_STYLE + "]"]
    for k, (title, lines) in enumerate(panels):
        opt = f"title={{{title}}}"
        if k >= 2:
            opt += r", xlabel={Excess over the user's own BC list, $x$}"
        if k == 0:
            opt += (r", legend to name=excesslegend, legend columns=4, legend style={font=\scriptsize, draw=gray!50, "
                    r"/tikz/every even column/.append style={column sep=5pt}}")
        out.append(rf"\nextgroupplot[{opt}]")
        out += lines
    out += [r"\end{groupplot}", r"\end{tikzpicture}", "", r"\vspace{0.2em}", r"\pgfplotslegendfromname{excesslegend}",
            r"\caption{How far lists exceed their user's own BC list (ten seeds, user--seed pairs). Each curve gives the "
            r"share of pairs whose list exceeds the BC list by more than $x$; the value at $x=0$ is the violation rate. "
            r"Left: own-score conflict, the gate's criterion, on which PU is zero by construction. Right: the shared "
            r"rank measure $R_\tau$, on which no policy is protected but PU and the binary fallback exceed BC less often "
            r"and by less than global weights. On KuaiRand, G-conf coincides with IQL.}",
            r"\label{fig:excess}", r"\end{figure*}"]
    (HERE / "fig_excess_autogen.tex").write_text("\n".join(out) + "\n", encoding="utf-8")
    return checks


def fig_tradeoff():
    panels = []
    for m, xl in (("r_tau", r"$R_\tau$ (lower is better)"), ("c_b", r"$C_b$ (lower is better)")):
        for ds in ("KuaiRec", "KuaiRand"):
            sm = pd.read_csv(SUMMARY[ds]).set_index("arm")
            cal = sm[sm.index.str.startswith("Cal-grid@")].copy()
            cal["lam"] = cal.index.str.replace("Cal-grid@", "", regex=False).astype(float)
            cal = cal[cal.lam < 0.999].sort_values("lam")
            x, y = cal[f"{m}_mean"].to_numpy(), cal["ndcg@10_mean"].to_numpy()
            lines = [rf"\addplot[dashed, thick, color=salGray, mark=*, mark size=1.1pt] coordinates {{{coords(x, y, 5)}}};"]
            first = (m, ds) == ("r_tau", "KuaiRec")
            if first:
                lines[-1] += r"\addlegendentry{Semantic re-ranker, $\lambda\in\{0,0.05,\ldots,0.95\}$}"
            pts = [("PU", r"only marks, mark=star, mark size=4.5pt, very thick, color=salRed", r"Per-user gate (PU)"),
                   ("PU-bin", r"only marks, mark=diamond*, mark size=2.6pt, color=salGreen", r"Binary fallback"),
                   ("G-conf", r"only marks, mark=triangle*, mark size=2.4pt, color=salOrange", r"G-conf"),
                   ("G-acc", r"only marks, mark=triangle*, mark size=2.4pt, mark options={rotate=180}, color=salPurple", r"G-acc"),
                   ("BC", r"only marks, mark=square*, mark size=1.8pt, color=black!70", r"BC")]
            for arm, sty, lab in pts:
                px, py = sm.loc[arm, f"{m}_mean"], sm.loc[arm, "ndcg@10_mean"]
                lines.append(rf"\addplot[{sty}] coordinates {{({px:.5f},{py:.5f})}};" + (rf"\addlegendentry{{{lab}}}" if first else ""))
            for lam, anchor in ((0.0, "south"), (0.5, "north"), (0.95, "south")):
                r = cal[np.isclose(cal.lam, lam)].iloc[0]
                lines.append(rf"\node[font=\scriptsize, color=salGray, anchor={anchor}] at (axis cs:{r[f'{m}_mean']:.5f},{r['ndcg@10_mean']:.5f}) {{$\lambda{{=}}{lam:g}$}};")
            xs = np.r_[x, [sm.loc[a, f"{m}_mean"] for a, _, _ in pts]]
            ys = np.r_[y, [sm.loc[a, "ndcg@10_mean"] for a, _, _ in pts]]
            pad_x, pad_y = 0.08 * (xs.max() - xs.min()), 0.08 * (ys.max() - ys.min())
            lim = (xs.min() - pad_x, xs.max() + pad_x, ys.min() - pad_y, ys.max() + 2.0 * pad_y)
            short = r"$R_\tau$" if m == "r_tau" else r"$C_b$"
            panels.append((f"({chr(97 + len(panels))}) {ds}, {short}", xl, lim, lines, first))
    out = [r"\begin{figure*}[!t]", r"\centering", r"\begin{tikzpicture}",
           r"\begin{groupplot}[group style={group size=2 by 2, horizontal sep=1.6cm, vertical sep=1.6cm},",
           r"  width=0.46\textwidth, height=4.6cm, ylabel={NDCG@10},", "  " + AXIS_STYLE + "]"]
    for title, xl, (x0, x1, y0, y1), lines, first in panels:
        opt = f"title={{{title}}}, xlabel={{{xl}}}, xmin={x0:.4f}, xmax={x1:.4f}, ymin={y0:.5f}, ymax={y1:.5f}"
        if first:
            opt += (r", legend to name=tradelegend, legend columns=6, legend style={font=\scriptsize, draw=gray!50, "
                    r"/tikz/every even column/.append style={column sep=5pt}}")
        out.append(rf"\nextgroupplot[{opt}]")
        out += lines
    out += [r"\end{groupplot}", r"\end{tikzpicture}", "", r"\vspace{0.2em}", r"\pgfplotslegendfromname{tradelegend}",
            r"\caption{Semantic re-ranker versus per-user control (ten-seed means). The re-ranker interpolates the IQL "
            r"score with history similarity; $\lambda=0$ is IQL. Top: against rank disagreement $R_\tau$, high $\lambda$ "
            r"reaches far lower values than the gate without losing NDCG@10. Bottom: against $C_b$, the re-ranker stays "
            r"above the gate at every $\lambda$. On KuaiRand, G-conf coincides with IQL ($\lambda=0$). Pure semantic "
            r"ranking ($\lambda=1$) lies off the plotted range, with NDCG@10 0.043 on KuaiRec and 0.003 on KuaiRand.}",
            r"\label{fig:tradeoff}", r"\end{figure*}"]
    (HERE / "fig_tradeoff_autogen.tex").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    for c in fig_excess():
        print(c)
    fig_tradeoff()
    print("written fig_excess_autogen.tex, fig_tradeoff_autogen.tex")
