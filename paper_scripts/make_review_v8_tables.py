"""Build the exhibits for referee edits 3 and 4 from the review_v8 result files.

Inputs (computed by the authors from the existing seed files):
  gate_variants_20261207/repo/experiments/review_v8/results/{decomposition,placebo_ratios,violation_by_alpha,anchors_rid}.csv
Outputs (in this folder):
  decomp_table.tex            main text, KuaiRec decomposition
  decomp_kuairand_table.tex   supplement, KuaiRand decomposition
  anchors_table.tex           supplement, anchors under R_ID
  violation_alpha_table.tex   supplement, per-alpha violation rates of global mixing
  placebo_table.tex           ratio columns replaced by ratio [95% CI] (rerunnable: reads the current file)
Usage: python make_review_v8_tables.py
"""
import csv
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = Path(r"D:\PHD\SALSARec\gate_variants_20261207\repo\experiments\review_v8\results")


def rows(name):
    with open(RES / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def num(x, d):
    s = f"{float(x):+.{d}f}" if float(x) < 0 else f"{float(x):.{d}f}"
    return s.replace("-", "$-$")


def ci(e, lo, hi, d):
    return f"{num(e, d)} [{num(lo, d)}, {num(hi, d)}]"


# ---------------------------------------------------------------- decomposition
dec = {}
for r in rows("decomposition.csv"):
    dec[(r["dataset"], r["reference"], r["comparator"], r["component"])] = r


def decomp_rows(ds):
    out = []
    for comp in ("G-acc", "G-conf"):
        for ref, lab in (("real", r"$R_{\mathrm{ID}}$"), ("perm", "Permuted"), ("gauss", "Gaussian")):
            d = dec[(ds, ref, comp, "PU-G")]
            a = dec[(ds, ref, comp, "A_excess_removed")]
            b = float(dec[(ds, ref, comp, "B_G_slack_below_BC")]["effect"])
            c = float(dec[(ds, ref, comp, "C_gate_slack_below_BC")]["effect"])
            s = dec[(ds, ref, comp, "share_A_of_|PU-G|")]
            delta_ok = float(d["ci_high"]) < 0
            share = ci(s["effect"], s["ci_low"], s["ci_high"], 2) if delta_ok else "n/a"
            out.append(f"Gate $-$ {comp} & {lab} & {ci(d['effect'], d['ci_low'], d['ci_high'], 4)} & "
                       f"{ci(a['effect'], a['ci_low'], a['ci_high'], 4)} & {num(c - b, 4)} & {share} \\\\")
        out.append(r"\midrule")
    return out[:-1]


CAP = (r"Decomposition of the Gate's Conf advantage over a global weight G, $\Delta=\text{Gate}-G=-A-(C-B)$, "
       r"with $A=\mathrm{E}[(\conf(G)-\conf(\mathrm{BC}))^{+}]$ the excess above each user's BC level that per-user selection removes, "
       r"$B=\mathrm{E}[(\conf(\mathrm{BC})-\conf(G))^{+}]$ the global weight's slack below BC, and "
       r"$C=\mathrm{E}[\conf(\mathrm{BC})-\conf(\text{Gate})]$ the Gate's slack below BC; expectations over user--seed pairs, each reference scored on itself. "
       r"Share: $A/|\Delta|$. 95\% intervals: shared seed-and-user bootstrap, 10,000 draws ($C-B$: point estimate only). "
       r"n/a: share undefined because $\Delta$'s interval includes zero or $\Delta>0$.")


def decomp_table(ds, label, star, title):
    env = "table*" if star else "table"
    lines = [rf"\begin{{{env}}}[!t]", r"\centering",
             rf"\caption{{{title} {CAP}}}", rf"\label{{{label}}}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\resizebox{\textwidth}{!}{%" if star else r"\resizebox{\columnwidth}{!}{%",
             r"\begin{tabular}{@{}llcccc@{}}", r"\toprule",
             r"Contrast & Reference & $\Delta$ [95\% CI] & $A$ [95\% CI] & $C-B$ & Share $A/|\Delta|$ [95\% CI] \\",
             r"\midrule"] + decomp_rows(ds) + [r"\bottomrule", r"\end{tabular}}", rf"\end{{{env}}}", ""]
    return "\n".join(lines)


(HERE / "decomp_table.tex").write_text(
    decomp_table("kuairec", "tab:decomp", True, r"Where the Gate's advantage comes from (KuaiRec)."), encoding="utf-8")
(HERE / "decomp_kuairand_table.tex").write_text(
    decomp_table("kuairand", "tab:decompkr", True, r"Decomposition of the Gate's advantage on KuaiRand."), encoding="utf-8")

# ---------------------------------------------------------------- anchors
an = {(r["dataset"], r["arm"]): r for r in rows("anchors_rid.csv")}
lines = [r"\begin{table}[!t]", r"\centering",
         r"\caption{Anchor lists under $R_{\mathrm{ID}}$ (ten-seed means). Semantic-only: top-10 candidates by $a_{u,i}$; random: uniformly random candidates. "
         r"Conf of the semantic-only list is zero by construction and undefined for random lists (no policy scores). "
         r"$C_{\mathrm{rank}}$: conflict with rank-position scores in place of $f$ (dropped as a measure because it ranks the KuaiRec semantic-only list above random lists). "
         r"$R_\tau$: rank disagreement; Close: semantic closeness.}",
         r"\label{tab:anchors}", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{@{}llcccc@{}}", r"\toprule",
         r"Data & Anchor & Conf & $C_{\mathrm{rank}}$ & $R_\tau$ & Close \\", r"\midrule"]
for ds, dl in (("kuairec", "KuaiRec"), ("kuairand", "KuaiRand")):
    for arm, al in (("ANCHOR/semantic_only", "Semantic-only"), ("ANCHOR/random", "Random")):
        r = an[(ds, arm)]
        conf = "0" if r["c_score_mean"] not in ("", None) else "--"
        lines.append(f"{dl} & {al} & {conf} & {float(r['c_rank_mean']):.3f} & {float(r['r_tau_mean']):.3f} & {float(r['s_abs_mean']):.3f} \\\\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
(HERE / "anchors_table.tex").write_text("\n".join(lines), encoding="utf-8")

# ---------------------------------------------------------------- per-alpha violations
va = {}
for r in rows("violation_by_alpha.csv"):
    va[(r["dataset"], r["reference"], round(float(r["alpha"]), 2))] = r


def pct(x):
    return f"{100 * float(x):.1f}"


def rng(ds, ref):
    v = [float(va[(ds, ref, a)]["viol_own"]) for (d, rf, a) in va if d == ds and rf == ref and a > 0]
    return f"{100 * min(v):.1f}--{100 * max(v):.1f}\\%"


ranges = "; ".join(f"{dl} {rng(ds, 'real')} ($R_{{\\mathrm{{ID}}}}$), {rng(ds, 'perm')} (permuted), {rng(ds, 'gauss')} (Gaussian)"
                   for ds, dl in (("kuairec", "KuaiRec"), ("kuairand", "KuaiRand")))
lines = [r"\begin{table*}[!t]", r"\centering",
         r"\caption{Violation rates of single global weights $\alpha$ (share of user--seed pairs, \%, whose list exceeds the user's own BC list on the stated measure), "
         r"under the real reference and the two placebo references (each run scored on its own reference; ten seeds). Selected $\alpha$ of the 0.05 grid; "
         r"$\alpha=0$ is BC (0\%). Range of the Conf violation rate over all $\alpha\in\{0.05,\ldots,1\}$: " + ranges + ".}",
         r"\label{tab:violalpha}", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{@{}llccccccccc@{}}", r"\toprule",
         r" & & \multicolumn{3}{c}{Conf} & \multicolumn{3}{c}{$C_b$} & \multicolumn{3}{c}{$R_\tau$} \\",
         r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(l){9-11}",
         r"Data & $\alpha$ & $R_{\mathrm{ID}}$ & Perm. & Gauss. & $R_{\mathrm{ID}}$ & Perm. & Gauss. & $R_{\mathrm{ID}}$ & Perm. & Gauss. \\",
         r"\midrule"]
for ds, dl in (("kuairec", "KuaiRec"), ("kuairand", "KuaiRand")):
    for a in (0.05, 0.10, 0.25, 0.50, 0.75, 1.00):
        cells = [pct(va[(ds, ref, a)][m]) for m in ("viol_own", "viol_c_b", "viol_r_tau") for ref in ("real", "perm", "gauss")]
        lines.append(f"{dl} & {a:.2f} & " + " & ".join(cells) + r" \\")
    lines.append(r"\midrule")
lines = lines[:-1] + [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
(HERE / "violation_alpha_table.tex").write_text("\n".join(lines), encoding="utf-8")

# ---------------------------------------------------------------- placebo ratio CIs
pr = {}
for r in rows("placebo_ratios.csv"):
    pr[(r["dataset"], r["comparator"], r["measure"], r["placebo"])] = r


def rcell(ds, comp, meas, plc):
    r = pr[(ds, comp, meas, plc)]
    if r["real_excludes_0"] != "True":
        return "n/a"
    return f"{num(r['ratio'], 2)} [{num(r['ratio_ci_low'], 2)}, {num(r['ratio_ci_high'], 2)}]"


p = HERE / "placebo_table.tex"
t = p.read_text(encoding="utf-8")
MEAS = {"Conf": "own", "$C_b$": "c_b", "$R_\\tau$": "r_tau"}
out, ds = [], None
for line in t.splitlines():
    if line.startswith(r"\multicolumn{6}{@{}l}{\emph{KuaiRec}}"):
        ds = "kuairec"
    elif line.startswith(r"\multicolumn{6}{@{}l}{\emph{KuaiRand}}"):
        ds = "kuairand"
    elif line.startswith(r"\multicolumn{6}{@{}l}{\emph{Cross-evaluation"):
        ds = "cross"
    m = re.match(r"^Gate \$-\$ (G-conf|G-acc) & (Conf|\$C_b\$|\$R_\\tau\$|NDCG@10) & (.*) & (.*) & (.*) & ([^&]*)\\\\$", line)
    if m and ds in ("kuairec", "kuairand"):
        comp, meas = m.group(1), m.group(2)
        if meas == "NDCG@10":
            rp = rg = "--"
        else:
            rp, rg = rcell(ds, comp, MEAS[meas], "perm"), rcell(ds, comp, MEAS[meas], "gauss")
        line = f"Gate $-$ {comp} & {meas} & {m.group(3)} & {m.group(4)} & {m.group(5)} & {rp} & {rg} \\\\"
    elif line.startswith("G-conf & Viol.") or line.startswith("KuaiR") or line.startswith(" & & & Gate-perm"):
        line = re.sub(r"\\\\$", r"& \\\\", line)
    out.append(line)
t = "\n".join(out) + "\n"
t = t.replace(r"\begin{tabular}{@{}llcccc@{}}", r"\begin{tabular}{@{}llccccc@{}}")
t = t.replace(r"Contrast & Measure & Real $R_{\mathrm{ID}}$ & Permuted & Gaussian & Ratio (P / G) \\",
              r"Contrast & Measure & Real $R_{\mathrm{ID}}$ & Permuted & Gaussian & Ratio P [95\% CI] & Ratio G [95\% CI] \\")
t = t.replace(r"\multicolumn{6}{@{}l}", r"\multicolumn{7}{@{}l}")
t = t.replace(r"Ratio: placebo effect divided by the real-reference effect (only informative where the real effect is clearly negative).",
              r"Ratio: placebo effect divided by the real-reference effect, with a 95\% interval computed within each bootstrap draw; reported only where the real effect's interval excludes zero (n/a otherwise). The pre-specified verdict uses the point ratio: reference-agnostic when every point ratio is at least 0.75 and every placebo interval excludes zero; the intervals are additional information.")
p.write_text(t, encoding="utf-8")
print("written decomp_table.tex, decomp_kuairand_table.tex, anchors_table.tex, violation_alpha_table.tex; placebo_table.tex updated")
