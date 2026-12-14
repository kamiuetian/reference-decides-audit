"""Generate ablation_table.tex and robust_table.tex from the robust-criterion study.

Inputs (read-only):
  gate_variants_20261207/results_robust_{kuairec,kuairand}_v1/{rid,tag}/...
  gate_variants_20261207/results_dense_{...}/partB_arm_summary.csv  (alpha_max = 1 sweep row)
"""
import json
import sys
from pathlib import Path

import pandas as pd

GV = Path(r"D:/PHD/SALSARec/gate_variants_20261207")
OUT = Path(__file__).resolve().parent
ROB = {"kuairec": GV / "results_robust_kuairec_v1", "kuairand": GV / "results_robust_kuairand_v1"}
PARTB = {"kuairec": GV / "results_dense_kuairec_v1/full/partB_arm_summary.csv",
         "kuairand": GV / "results_dense_kuairand_v1/partB_arm_summary.csv"}
NAME = {"kuairec": "KuaiRec", "kuairand": "KuaiRand"}


def f3(x, d=3):
    if pd.isna(x):
        return "--"
    t = f"{x + (5e-9 if x >= 0 else -5e-9):.{d}f}"
    return t.replace("-", "$-$")


def pct(x):
    return "--" if pd.isna(x) else f"{100 * x + 1e-9:.1f}"


def ci(row, d=3):
    e, lo, hi = row["effect"], row["ci_low"], row["ci_high"]
    s = lambda v: (f"{v:+.{d}f}").replace("-", "$-$")
    return f"{s(e)} [{s(lo)}, {s(hi)}]"


def holm(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


# ---------------------------------------------------------------- ablation
ABL = [("PU", "Full gate (own-score criterion, graded)"),
       ("PU-bin", "Binary fallback instead of graded search"),
       ("SWEEP1", "No accuracy cap ($\\alpha_{\\max}=1$)"),
       ("PU-Cb", "Criterion $C_b$ instead of own score"),
       ("PU-Rtau", "Criterion $R_\\tau$ instead of own score"),
       ("G-conf", "No per-user gate: global weight (G-conf)"),
       ("IQL", "No gate: IQL ($\\alpha=1$ for all users)"),
       ("BC", "Reference only: BC ($\\alpha=0$)")]


def ablation():
    lines = [r"\begin{table*}[t]", r"\centering",
             r"\caption{Gate ablation under the full-coverage reference $R_{\mathrm{ID}}$ (ten-seed means). Each row removes or replaces one component of the gate; all other components are unchanged. Viol.: share of user--seed pairs whose list is more conflicted than the user's own BC list on that measure. The criterion variants apply the same gate with $C_b$ or $R_\tau$ in place of own-score conflict. On KuaiRec the validation rule already selects $\alpha_{\max}=1$ on every seed, so the no-cap row equals the full gate; on KuaiRand it is from the archived $\alpha_{\max}$ sweep, for which shared measures were not computed (--). On KuaiRand IQL meets the average constraint, so G-conf equals IQL.}",
             r"\label{tab:ablation}", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{@{}lccccccc@{}}", r"\toprule",
             r"Variant & NDCG@10 & Own & $C_b$ & $R_\tau$ & Viol.\ own (\%) & Viol.\ $C_b$ (\%) & Viol.\ $R_\tau$ (\%) \\",
             r"\midrule"]
    for ds in ("kuairec", "kuairand"):
        sm = pd.read_csv(ROB[ds] / "rid/arm_summary.csv").set_index("arm")
        pb = pd.read_csv(PARTB[ds]).set_index("arm")
        lines.append(r"\multicolumn{8}{@{}l}{\emph{" + NAME[ds] + r"}} \\")
        for arm, label in ABL:
            if arm == "SWEEP1":
                r = pb.loc["PU-sweep@1.00"]
                same = abs(r["ndcg@10_mean"] - sm.loc["PU", "ndcg@10_mean"]) < 1e-9 and abs(r["avg_conflict_mean"] - sm.loc["PU", "own_mean"]) < 1e-9
                if same:
                    lines.append(label + r" & \multicolumn{7}{c}{identical to the full gate} \\")
                    continue
                vals = [f"{r['ndcg@10_mean']:.4f}", f3(r["avg_conflict_mean"]), "--", "--", pct(r["violation_mean"]), "--", "--"]
            else:
                r = sm.loc[arm]
                vals = [f"{r['ndcg@10_mean']:.4f}", f3(r["own_mean"]), f3(r["c_b_mean"]), f3(r["r_tau_mean"]),
                        pct(r["viol_own_mean"]), pct(r["viol_c_b_mean"]), pct(r["viol_r_tau_mean"])]
            lines.append(label + " & " + " & ".join(vals) + r" \\")
        if ds == "kuairec":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (OUT / "ablation_table_autogen.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- robustness contrasts
MEAS = {"own": "Own", "c_b": "$C_b$", "r_tau": "$R_\\tau$", "ndcg@10": "NDCG@10", "kl": "KL", "c_q": "$C_q$"}
CON = {"PU-Cb - G-conf-Cb": "PU-$C_b$ $-$ G-conf-$C_b$", "PU-Cb - G-acc-Cb": "PU-$C_b$ $-$ G-acc-$C_b$",
       "PU - G-conf": "PU $-$ G-conf", "PU - G-acc": "PU $-$ G-acc"}


def block(title, df, d=3):
    out = [r"\multicolumn{4}{@{}l}{\emph{" + title + r"}} \\"]
    for _, r in df.iterrows():
        dd = 4 if r["measure"] == "ndcg@10" else d
        out.append(f"{CON.get(r['contrast'], r['contrast'])} & {MEAS[r['measure']]} & {ci(r, dd)} & {holm(r['holm_tail'])} \\\\")
    return out


def robust():
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Pre-specified robustness contrasts (Section~\ref{sec:robust}). Differences with 95\% shared-user bootstrap intervals (10,000 draws) and Holm-adjusted $p$ within each family. Suffix $C_b$: gate and global weights selected with $C_b$ as the criterion. KL: Steck's calibration divergence over KuaiRec first-level categories (lower is better calibrated).}",
             r"\label{tab:robust}", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{@{}llcc@{}}", r"\toprule",
             r"Contrast & Measure & Difference [95\% CI] & Holm $p$ \\", r"\midrule"]
    kr = pd.read_csv(ROB["kuairec"] / "rid/primary_contrasts.csv")
    kd = pd.read_csv(ROB["kuairand"] / "rid/primary_contrasts.csv")
    kt = pd.read_csv(ROB["kuairand"] / "tag/primary_contrasts.csv")
    f1 = lambda d: d[d.contrast.str.startswith("PU-Cb") & (d.measure != "kl")]
    lines += block("F1: shared criterion $C_b$, KuaiRec, $R_{\\mathrm{ID}}$", f1(kr))
    lines += block("F1: shared criterion $C_b$, KuaiRand, $R_{\\mathrm{ID}}$", f1(kd))
    kl = kr[kr.measure == "kl"]
    if len(kl):
        lines.append(r"\midrule")
        lines += block("F2: category calibration, KuaiRec", kl, d=4)
    lines.append(r"\midrule")
    lines += block("F3: KuaiRand, tag reference $R_{\\mathrm{tag}}$", kt)
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "robust_table_autogen.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    ablation()
    robust()
    print("written", OUT / "ablation_table_autogen.tex", OUT / "robust_table_autogen.tex")
