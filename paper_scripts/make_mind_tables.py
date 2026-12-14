"""Tables for the MIND replication (EXPERIMENT_PLAN_mind_replication.md): main-text summary and supplement detail.
Reads repo/experiments/mind_replication/results/{record.json, contrasts.csv}. Usage: python make_mind_tables.py
"""
import json
from pathlib import Path

import pandas as pd

R = Path(r"D:\PHD\SALSARec\gate_variants_20261207\repo\experiments\mind_replication\results")
rec = json.loads((R / "record.json").read_text())
con = pd.read_csv(R / "contrasts.csv")
A = rec["validity"]["auc"]
W = json.loads((R.parent / "addendum2" / "results" / "addendum2_record.json").read_text())["auc"]


def ci(x, d=3):
    return f"{x['effect']:.{d}f} [{x['ci_low']:.{d}f}, {x['ci_high']:.{d}f}]"


def cs(x, d=4):
    return f"${x['effect']:+.{d}f}$ [${x['ci_low']:+.{d}f}$, ${x['ci_high']:+.{d}f}$]"


def g(gate, scored, contrast, m):
    return con[(con.gate_ref == gate) & (con.scored_ref == scored) & (con.contrast == contrast) & (con.measure == m)].iloc[0]


cshare = rec["constant_share"]
ret = max(cshare["ret"].values()) * 100; retm = min(cshare["ret"].values()) * 100
catlo, cathi = min(cshare["cat"].values()) * 100, max(cshare["cat"].values()) * 100
ev = {r: g("-", r, "EV - BC", "own") for r in ("ret", "text", "perm", "gauss")}
v1 = rec["V1"]
an = rec["anchors"]
xv = rec["cross_eval_violation"]
main = [r"\begin{table}[!t]", r"\centering",
        r"\caption{Replication on MIND-small news (18,513 test impressions; pre-specified except the post hoc warm-item results). $R_{\mathrm{text}}$: MiniLM embeddings of title and abstract. AUC: clicked against shown-but-not-clicked items; warm: items with earlier clicks. Details: Supplement~S17.}",
        r"\label{tab:mind}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{0.2\columnwidth}>{\raggedright\arraybackslash}p{0.54\columnwidth}>{\raggedright\arraybackslash}p{0.2\columnwidth}@{}}",
        r"\toprule", r"Check & MIND outcome & Verdict \\", r"\midrule",
        f"1 Coverage & Synthetic top-200 $R_{{\\mathrm{{ret}}}}$ constant in {ret:.0f}\\% of lists, $R_{{\\mathrm{{text}}}}$ in 0\\%; EV $-$ BC Conf $+{ev['ret'].effect:.3f}$ vs.\\ ${ev['text'].effect:+.3f}$, $C_b$ ${g('-','ret','EV - BC','c_b').effect:+.3f}$ vs.\\ ${g('-','text','EV - BC','c_b').effect:+.3f}$ & $R_{{\\mathrm{{ret}}}}$ flagged \\\\",
        f"2 Category validity & V1 {v1['V1']:.3f} vs.\\ chance {v1['chance']:.3f} (ratio {v1['ratio']:.2f}; no category names in the text) & Pass \\\\",
        f"3 Engagement validity & All items: $R_{{\\mathrm{{text}}}}$ {ci(A['text'])} (placebos at chance); controls 0.48--0.50. Warm items (post hoc): MF {W['mf']['effect']:.3f} and co-click {W['B']['effect']:.3f} pass, SVD {W['svd']['effect']:.3f} fails; $R_{{\\mathrm{{text}}}}$ {W['text']['effect']:.3f}, $R_{{\\mathrm{{cat}}}}$ {W['cat']['effect']:.3f}, training popularity 0.575 & Inconclusive (all items: no control passes; warm, post hoc: not above popularity) \\\\",
        f"4 Anchors & $R_\\tau$ semantic-only {an['sem_rtau']['effect']:.3f}, random {an['rnd_rtau']['effect']:.3f}; EV $-$ BC under $R_{{\\mathrm{{text}}}}$ within a quarter of both placebos on Conf and $C_b$ & Anchors pass; $R_{{\\mathrm{{text}}}}$ near-null (magnitude rule) \\\\",
        f"5 Placebo & Gate $-$ G-acc Conf ${g('text','text','Gate - G-acc','own').effect:+.3f}$ (real), ${g('perm','perm','Gate - G-acc','own').effect:+.3f}$, ${g('gauss','gauss','Gate - G-acc','own').effect:+.3f}$ (placebos); placebo-gated lists above BC under $R_{{\\mathrm{{text}}}}$: {100*xv['perm']:.1f}\\%, {100*xv['gauss']:.1f}\\% (real gate 0\\%) & Mixed: 10 of 12 ratios ${{\\ge}}0.75$ \\\\",
        r"\bottomrule", r"\end{tabular}", r"\end{table}"]
Path("mind_table.tex").write_text("\n".join(main) + "\n", encoding="utf-8")

# supplement detail: validity and gate contrasts
NAME = {"text": "$R_{\\mathrm{text}}$", "cat": "$R_{\\mathrm{cat}}$", "svd": "Control: SVD-64 history similarity", "mf": "Control: MF score",
        "B": "Control: co-click score (BC analogue)", "E": "Recent popularity (EV analogue)", "pop": "Training popularity"}
S = [r"\begin{table*}[!t]", r"\centering",
     r"\caption{MIND replication details. Upper block: engagement validity, per-impression AUC of clicked against shown-but-not-clicked items, averaged per user (2,000-draw user bootstrap), with the user state at the impression and at the training boundary. Lower block: Gate contrasts under each gating reference (alpha$_{\max}$ and both global weights re-selected per reference on validation), 10,000-draw user bootstrap; Holm-adjusted $p\le0.001$ except the Gaussian-gated NDCG@10 cross-evaluation ($p_{\mathrm{Holm}}=0.037$) and where an interval includes zero. Under $R_{\mathrm{text}}$ and both placebos G-conf selects $\alpha=1$ and is EV; under the Gaussian placebo G-acc does too, so its two rows coincide.}",
     r"\label{tab:mindsupp}", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}lcc@{}}", r"\toprule",
     r"Score & AUC, state at impression & AUC, training-boundary state \\", r"\midrule"]
for k in ("text", "cat", "svd", "mf", "B", "E", "pop"):
    tb = {"text": "text_tb", "cat": "cat_tb", "svd": "svd_tb", "B": "B_tb"}.get(k)
    S.append(f"{NAME[k]} & {ci(A[k])} & {ci(A[tb]) if tb else '--'} \\\\")
S += [r"\midrule", r"Gating reference: contrast & Conf & $C_b$ / $R_\tau$ / NDCG@10 \\", r"\midrule"]
for gr, lab in (("text", "$R_{\\mathrm{text}}$"), ("perm", "Permuted"), ("gauss", "Gaussian"), ("cat", "$R_{\\mathrm{cat}}$")):
    for c in ("Gate - G-conf", "Gate - G-acc"):
        o = g(gr, gr, c, "own")
        rest = " / ".join(f"${g(gr, gr, c, m).effect:+.4f}$" for m in ("c_b", "r_tau", "ndcg"))
        S.append(f"{lab}: {c.replace('-', '$-$')} & {cs(o)} & {rest} \\\\")
for gr, lab in (("perm", "Permuted"), ("gauss", "Gaussian")):
    o = g(gr, "text", "PlaceboGate - realGate", "own")
    rest = " / ".join(f"${g(gr, 'text', 'PlaceboGate - realGate', m).effect:+.4f}$" for m in ("c_b", "r_tau", "ndcg"))
    S.append(f"{lab}-gated $-$ real Gate, scored under $R_{{\\mathrm{{text}}}}$ & {cs(o)} & {rest} \\\\")
S += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
Path("mind_supp_table.tex").write_text("\n".join(S) + "\n", encoding="utf-8")
print("wrote mind_table.tex, mind_supp_table.tex")
