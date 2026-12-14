"""Apply decision rules D1/D2 of EXPERIMENT_PLAN_validity_hard.md to the kernel output.

The Kaggle kernel hit the 12-hour limit while computing `bgezh`: its w1/w3/w10 cells were
printed to the log but the reference was never written to validity_hard.json, and its
wall/AG/SMD cells were not computed. Those cells are recovered from the log (point estimate
and 95% CI as printed) or marked as not computed.

Usage: python make_decision.py <validity_hard.json> <kernel.log> <out_dir>
"""
import ast
import csv
import json
import os
import re
import sys

REFS = ("svd64", "minilm_id", "mml12", "bgezh")
WINDOWS = ("w1", "w3", "w10", "wall")


def parse_log(path):
    entries = json.load(open(path, encoding="utf-8"))
    out = {}
    pat = re.compile(r"^(svd64|minilm_id|mml12|bgezh) (1|3|10|None) (\{.*\})\s*$")
    for e in entries:
        for line in e.get("data", "").splitlines():
            m = pat.match(line.strip())
            if not m:
                continue
            ref, w, d = m.group(1), m.group(2), ast.literal_eval(m.group(3))
            wk = "wall" if w == "None" else "w" + w
            out.setdefault(ref, {})[wk] = {k: {"auc": v[0], "ci": list(v[1])} for k, v in d.items()}
    return out


def main(json_path, log_path, out_dir):
    res = json.load(open(json_path, encoding="utf-8"))
    logres = parse_log(log_path)
    source = {}
    for ref in REFS:
        if ref not in res:
            res[ref] = dict(logres.get(ref, {}))
            source[ref] = "log (reference not completed: 12-hour Kaggle limit)"
        else:
            source[ref] = "validity_hard.json"

    def cell(ref, key, measure=None):
        r = res[ref].get(key)
        if r is None:
            return None
        return r[measure] if measure else r

    pc = res["svd64"]["w3"]
    d1 = bool(pc["R"]["ci"][0] > 0.55 and pc["A"]["ci"][0] > 0.55)

    cond = {}
    for ref in ("mml12", "bgezh"):
        c = {}
        for w in WINDOWS:
            for k in ("R", "A"):
                x = cell(ref, w, k)
                c[f"{k}@{w}"] = None if x is None else bool(x["ci"][1] < 0.5)
        for k in ("AG", "SMD"):
            x = cell(ref, k)
            c[f"{k}@w3"] = None if x is None else bool(x["ci"][1] < 0.5)
        cond[ref] = c
    complete = all(v is not None for c in cond.values() for v in c.values())
    holds = all(v is not False for c in cond.values() for v in c.values())
    decision = {
        "D1_positive_control_passes": d1,
        "D1_svd64_w3": {"R": pc["R"], "A": pc["A"]},
        "D1_consequence": None if d1 else (
            "Plan: the paper must not claim anti-predictiveness; it may only state that "
            "history similarity was not shown to be predictive."),
        "D2_conditions": cond,
        "D2_complete": complete,
        "D2_holds_in_all_computed_conditions": holds,
        "D2_not_computed": {ref: [k for k, v in c.items() if v is None] for ref, c in cond.items()},
        "D2_robust": bool(d1 and complete and holds),
        "D2_note": "Descriptive only: D1 failed, so no anti-predictive claim is made regardless of D2.",
        "sources": source,
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "validity_hard_decision.json"), "w", encoding="utf-8") as f:
        json.dump(decision, f, indent=1)

    rows = []
    for ref in REFS:
        for key in WINDOWS + ("AG", "SM", "SMD"):
            r = res[ref].get(key)
            if r is None:
                rows.append({"reference": ref, "condition": key, "measure": "", "auc": "", "lo": "", "hi": "", "note": "not computed (time limit)"})
                continue
            if key in WINDOWS:
                for k in ("R", "A", "B"):
                    rows.append({"reference": ref, "condition": key, "measure": k, "auc": round(r[k]["auc"], 4),
                                 "lo": round(r[k]["ci"][0], 4), "hi": round(r[k]["ci"][1], 4), "note": ""})
            else:
                note = ""
                if key == "AG":
                    note = f"pop_balance={r.get('pop_balance_auc', float('nan')):.4f}; age_balance={r.get('age_balance_auc', float('nan')):.4f}"
                if key == "SM":
                    note = f"logpop_auc={r.get('pop_auc', float('nan')):.4f}"
                rows.append({"reference": ref, "condition": key, "measure": key, "auc": round(r["auc"], 4),
                             "lo": round(r["ci"][0], 4), "hi": round(r["ci"][1], 4), "note": note})
    with open(os.path.join(out_dir, "validity_hard_summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps({k: decision[k] for k in ("D1_positive_control_passes", "D2_complete",
                                                "D2_holds_in_all_computed_conditions", "D2_not_computed")}, indent=1))
    print("smd_duration_balance", res.get("smd_duration_balance"))


if __name__ == "__main__":
    main(*sys.argv[1:4])
