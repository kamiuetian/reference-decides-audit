"""Build supplement tables for the test-start RQ3 rerun and the KuaiRand
random-exposure Check 3 from the archived local analysis files.

Outputs: ts_rq3_table.tex, random_exposure_table.tex
"""
import json
import os

BS = "\\"
G = "D:/PHD/SALSARec/gate_variants_20261207"
LOCAL = {
    "kuairec": G + "/dl_rq3ts_kuairec/local/rq3_teststart_local.json",
    "kuairand": G + "/dl_rq3ts_kuairand/local/rq3_teststart_local.json",
}
CROSS = {
    "kuairec": G + "/dl_rq3ts_kuairec/local/cross_eval/cross_eval.json",
    "kuairand": G + "/dl_rq3ts_kuairand/local/cross_eval/cross_eval.json",
}
RANDREC = G + "/dl_rq3ts_kuairand/results/kuairand/run_record.json"
HERE = os.path.dirname(os.path.abspath(__file__))

REFS = {
    "kuairec": [("rid", "$R_{" + BS + "mathrm{ID}}$"),
                ("cat", "$R_{" + BS + "mathrm{cat}}$"),
                ("perm", "Permuted"),
                ("gauss", "Gaussian")],
    "kuairand": [("rid", "$R_{" + BS + "mathrm{ID}}$"),
                 ("tags", "$R_{" + BS + "mathrm{tag}}$"),
                 ("perm", "Permuted"),
                 ("gauss", "Gaussian")],
}
DSNAME = {"kuairec": "KuaiRec", "kuairand": "KuaiRand"}
MEAS = ["own", "c_q", "c_b", "r_tau", "ndcg@10"]


def num(x, d=4):
    s = f"{x:+.{d}f}"
    if float(s) == 0:
        s = f"{0:.{d}f}"
    return "$" + s.replace("-", "-") + "$"


def cell(ts, pipe):
    lo, hi = ts["ci_low"], ts["ci_high"]
    mark = "" if (lo > 0 or hi < 0) else BS + "textsuperscript{" + BS + "dag}"
    return num(ts["effect"]) + mark + " (" + num(pipe, 4) + ")"


def rq3_table():
    rows = []
    for ds in ("kuairec", "kuairand"):
        d = json.load(open(LOCAL[ds]))
        first_ds = True
        for key, label in REFS[ds]:
            r = d[key]
            ts = {(e["contrast"], e["measure"]): e for e in r["teststart"]}
            pp = {(e["contrast"], e["measure"]): e["effect"] for e in r["pipeline"]}
            robust = sum(1 for s in r["state"] if s["verdict"] == "state-robust")
            pci = {(e["contrast"], e["measure"]): (e["ci_low"], e["ci_high"]) for e in r["pipeline"]}
            for s in r["state"]:
                if s["verdict"] != "state-robust":
                    lo, hi = pci[(s["contrast"], s["measure"])]
                    if lo > 0 or hi < 0:
                        print("PIPELINE-SIGNIFICANT BUT NOT ROBUST:", ds, key, s)
            # pipeline-significant contrasts that keep sign and exclude zero
            for ci, con in enumerate(("PU - G-conf", "PU - G-acc")):
                cname = "Gate $-$ " + con.split(" - ")[1]
                cells = [cell(ts[(con, m)], pp[(con, m)]) for m in MEAS]
                lead = (DSNAME[ds] if (first_ds and ci == 0) else "")
                reflab = label if ci == 0 else ""
                rob = f"{robust}/8" if ci == 0 else ""
                rows.append(" & ".join([lead, reflab, cname] + cells + [rob]) + " " + BS + BS)
                first_ds = False
            rows.append(BS + "addlinespace[2pt]")
        rows[-1] = BS + "midrule"
    rows = rows[:-1]

    # cross evaluation violation rates
    cx = {ds: json.load(open(CROSS[ds])) for ds in CROSS}
    def viol(ds, pl):
        return 100 * cx[ds][pl]["summary"]["PU"]["viol_own"]
    cap = (
        "RQ3 with test-start histories (pre-specified; protocol " + BS + "texttt{f965a77}). "
        "Each policy is re-selected on validation with the training-state histories and evaluated on test "
        "with histories of the last three training-or-validation items, the state used by the positive control "
        "of Check~3; frozen models, seeds, and pools are unchanged (BC and EV test NDCG@10 match the archived runs to "
        "$10^{-16}$). Cells give the test-start effect and, in parentheses, the pipeline-state effect; "
        + BS + "textsuperscript{" + BS + "dag}~the test-start 95" + BS + "% interval includes zero "
        "(shared seed-and-user bootstrap, 10,000 draws). The last column counts the eight conflict contrasts that are "
        "state-robust by the pre-specified rule (test-start interval excludes zero with the pipeline-state sign); "
        "every contrast not counted was also indistinguishable from zero in the pipeline state, so no significant "
        "contrast changes sign. Placebo gates scored under the real test-start reference leave "
        f"{viol('kuairec','perm'):.1f}" + BS + "% and " + f"{viol('kuairec','gauss'):.1f}" + BS + "% (KuaiRec) and "
        f"{viol('kuairand','perm'):.1f}" + BS + "% and " + f"{viol('kuairand','gauss'):.1f}" + BS + "% (KuaiRand) "
        "of user--seed pairs above their BC list on Conf; the real-reference Gate leaves none. Placebo verdicts on $C_q$, which the protocol added: KuaiRec reference-agnostic under both placebos; KuaiRand mixed (permuted, ratio 0.54) and reference-dependent (Gaussian; Supplement~S18)."
    )
    out = [
        BS + "begin{table*}[!t]",
        BS + "centering",
        BS + "caption{" + cap + "}",
        BS + "label{tab:tsrq3}",
        BS + "scriptsize",
        BS + "setlength{" + BS + "tabcolsep}{3pt}",
        BS + "begin{tabular}{@{}lllccccc c@{}}",
        BS + "toprule",
        "Data & Reference & Contrast & Conf & $C_q$ & $C_b$ & $R_" + BS + "tau$ & NDCG@10 & Robust " + BS + BS,
        BS + "midrule",
    ] + rows + [BS + "bottomrule", BS + "end{tabular}", BS + "end{table*}", ""]
    with open(os.path.join(HERE, "ts_rq3_table.tex"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out))


PLAC = json.load(open(G + "/dl_rq3ts_kuairand/local/random_ref_minus_placebo.json"))["results"]["warm"]


def pl_txt(k):
    v = PLAC[k]
    return f"${v['diff']:+.3f}$ [${v['ci'][0]:+.3f}$, ${v['ci'][1]:+.3f}$]"


def fmt(n):
    return f"{n:,}".replace(",", "{,}")


def auc(x, d=3):
    return f"{x:.{d}f}"


def random_table():
    rr = json.load(open(RANDREC))
    info, rnd = rr["random_info"], rr["random"]
    order = [("svd64", "SVD-64 (control)"), ("mf", "MF (control)"), ("pop", "Log-popularity"),
             ("minilm_id", "$R_{" + BS + "mathrm{ID}}$"), ("minilm_id_perm", BS + "quad permuted"),
             ("minilm_id_gauss", BS + "quad Gaussian"),
             ("tags", "$R_{" + BS + "mathrm{tag}}$"), ("tags_perm", BS + "quad permuted"),
             ("tags_gauss", BS + "quad Gaussian")]
    verdict = {"svd64": "passes", "mf": "passes", "minilm_id": "fails", "tags": "passes"}
    rows = []
    for k, lab in order:
        cells = [lab]
        for part in ("warm", "all"):
            s = rnd[part]["summary"][k]
            cells.append(auc(s["auc"]) + " [" + auc(s["ci"][0]) + ", " + auc(s["ci"][1]) + "]")
            if k == "pop":
                cells.append("--")
            else:
                cells.append(num(s["minus_pop"], 3) + " [" + num(s["minus_pop_ci"][0], 3) + ", "
                             + num(s["minus_pop_ci"][1], 3) + "]")
        cells.append(verdict.get(k, ""))
        rows.append(" & ".join(cells) + " " + BS + BS)
    w, a = rnd["warm"]["summary"], rnd["all"]["summary"]
    cap = (
        "Engagement validity (Check~3) on KuaiRand's random-exposure log (pre-specified; protocol "
        + BS + "texttt{f965a77}). In the log, items are shown at random, so a reference that predicts which of them a "
        "user engages with carries relevance information free of exposure bias. A global cutoff at the first "
        "random-log timestamp separates the data: user histories, popularity, and the collaborative controls use only "
        "earlier processed interactions, so no scorer sees later interactions of other users. Pairs are random-log "
        "impressions of catalogue items (" + f"{100*info['rows_item_mapped_share']:.0f}" + BS + "% of log rows; all "
        + fmt(info['users']) + " users map), labelled with the pipeline's positive label; "
        "per-user AUC averaged over users with both labels. Warm: items with pre-cutoff interactions ("
        + f"{w['n_users']} users, " + fmt(w['pairs']) + " pairs, " + fmt(w['positives']) + " positives; primary). "
        + "All: every mapped item (" + f"{a['n_users']} users, " + fmt(a['pairs']) + " pairs)."
        + " $-$pop: paired difference from log-popularity on the same pairs. Protocol rule (pre-specified): a scorer "
        "passes if its AUC lower bound exceeds 0.5 and its difference from popularity has a lower bound above 0; a "
        "reference passes if it passes with both placebos at chance (interval containing 0.5). Under Check~3 as stated "
        "in the main text, which requires a lower bound above 0.55, neither control passes, so the test is "
        "inconclusive. On warm items $R_{" + BS + "mathrm{tag}}$ exceeds its permuted placebo by "
        + pl_txt("tags-tags_perm") + " but not its Gaussian placebo (" + pl_txt("tags-tags_gauss") + "; paired "
        "differences, exploratory). User bootstrap, 10,000 draws."
    )
    out = [
        BS + "begin{table*}[!t]",
        BS + "centering",
        BS + "caption{" + cap + "}",
        BS + "label{tab:randexp}",
        BS + "footnotesize",
        BS + "setlength{" + BS + "tabcolsep}{4pt}",
        BS + "begin{tabular}{@{}lccccl@{}}",
        BS + "toprule",
        " & " + BS + "multicolumn{2}{c}{Warm items} & " + BS + "multicolumn{2}{c}{All mapped items} & " + BS + BS,
        BS + "cmidrule(lr){2-3}" + BS + "cmidrule(lr){4-5}",
        "Scorer & AUC & $-$pop & AUC & $-$pop & Protocol rule " + BS + BS,
        BS + "midrule",
    ] + rows + [BS + "bottomrule", BS + "end{tabular}", BS + "end{table*}", ""]
    with open(os.path.join(HERE, "random_exposure_table.tex"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out))


if __name__ == "__main__":
    random_table()
    if all(os.path.exists(p) for p in LOCAL.values()):
        rq3_table()
    print("done")
