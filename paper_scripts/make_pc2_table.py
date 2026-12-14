"""Supplement table for the positive-control v2 study (EXPERIMENT_PLAN_positive_control_v2.md).
Reads repo/experiments/positive_control_v2/results/pc2_A1.json, pc2_A2.json. Usage: python make_pc2_table.py
"""
import json
from pathlib import Path

R = Path(r"D:\PHD\SALSARec\gate_variants_20261207\repo\experiments\positive_control_v2\results")
a1 = json.loads((R / "pc2_A1.json").read_text()); a2 = json.loads((R / "pc2_A2.json").read_text())
NAME = {"svd64": "Positive control: SVD-64 similarity", "mf": "Positive control: MF score (user $\\cdot$ item)",
        "minilm_id": "$R_{\\mathrm{ID}}$", "mml12": "$R_{\\mathrm{text\\text{-}ml}}$", "bgezh": "$R_{\\mathrm{text\\text{-}bge}}$"}
VAR = [("holdout", a2, "Random holdout within training (sanity)", ("mf", "svd64")),
       ("mf", a1, "Main split, model score", ("mf",)),
       ("warm", a1, "Main split, items with training interactions only", ("mf", "svd64", "minilm_id", "mml12", "bgezh")),
       ("teststart", a2, "History ending at the test start (training + validation)", ("mf", "svd64", "minilm_id", "mml12", "bgezh"))]


def c(x):
    return f"{x['auc']:.3f} [{x['ci'][0]:.3f}, {x['ci'][1]:.3f}]"


L = [r"\begin{table*}[!t]", r"\centering",
     r"\caption{Repaired positive control (pre-specified). Per-user AUC of each score for held-out positives against 50 random unseen items (R) and against unseen items within $\pm25$ popularity ranks (A), and for the immediate next view only against popularity-matched items (N); 2,000-draw user bootstrap. Negatives exclude the user's history items and held-out positives. SVD-64 similarity: cosine of an item with the normalized sum of the last three history items, using item factors of a rank-64 SVD of the history matrix; MF score: the same SVD's user factor $\cdot$ item factor. Sanity: 20\% of each training sequence (users with at least five interactions) held out at random, history and SVD from the rest. Warm: 8,599 of 9,958 items. Test start: history, seen items, popularity, and SVD from training plus validation interactions. Rule: a control passes if both lower bounds exceed 0.55; a reference fails if its A lower bound is at most 0.55. AG rows: a further pre-specified check (commit a02c0f5); balance of matched pairs: upload-day AUC 0.523, log-popularity AUC 0.511.}",
     r"\label{tab:pc2}", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
     r"Variant / score & R [95\% CI] & A [95\% CI] & N [95\% CI] \\", r"\midrule"]
for key, src, title, names in VAR:
    L.append(r"\multicolumn{4}{@{}l}{\emph{" + title + r"}} \\")
    for n in names:
        x = src[key][n]
        L.append(f"{NAME[n]} & {c(x['R'])} & {c(x['A'])} & {c(x['B']) if 'B' in x else '--'} \\\\")
ag = json.loads((Path(r"D:\PHD\SALSARec\gate_variants_20261207\repo\experiments\rq1_rescore\results") / "run_record.json").read_text())["AG_teststart"]
L.append(r"\multicolumn{4}{@{}l}{\emph{Test start, negatives matched on upload week and popularity (AG; A column)}} \\")
for n in ("mf", "svd64", "minilm_id", "mml12", "bgezh"):
    L.append(f"{NAME[n]} & -- & {c(ag[n])} & -- \\\\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
Path("pc2_table.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
comp = a1["completion_bgezh"]
print("bge completion: wall R", c(comp["wall"]["R"]), "A", c(comp["wall"]["A"]), "AG", c(comp["AG"]), "SM", c(comp["SM"]), "SMD", c(comp["SMD"]))
print("wrote pc2_table.tex")
