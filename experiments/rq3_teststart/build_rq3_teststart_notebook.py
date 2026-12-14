"""Build the Kaggle notebooks of EXPERIMENT_PLAN_rq3_teststart.md (KuaiRec and KuaiRand).

Reuses the input cells of build_text_notebook.py and the reference cell of build_pop_matched_notebook.py.
Usage: python build_rq3_teststart_notebook.py --out_dir kaggle_rq3_teststart
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

import build_pop_matched_notebook as bp
import build_text_notebook as bt

HERE = Path(__file__).resolve().parent
PLAN = HERE / "EXPERIMENT_PLAN_rq3_teststart.md"
KERNEL = {"kuairec": "muhammadkamrancs/salsarec-kuairec-rq3-teststart-v1",
          "kuairand": "muhammadjamalahmed/salsarec-kuairand-rq3-teststart-v1"}
EXTRA_DATA = {"kuairec": [], "kuairand": ["rajandasguptaml/kuairand-1k-sequential-recommendation-logs"]}
ARCHIVE = {"kuairec": HERE / "results_dense_kuairec_v1/full/partB_arm_summary.csv",
           "kuairand": HERE / "results_dense_kuairand_v1/partB_arm_summary.csv"}
MODULES = ("common_score.py", "pop_matched.py", "robust_criterion.py", "placebo.py", "validity_hard.py",
           "positive_control_v2.py", "cat_reference.py", "rq3_teststart.py")

RUN = '''import importlib
import common_score as cs, pop_matched as pm, robust_criterion as rc, placebo as pl, validity_hard as vh, positive_control_v2 as pc, cat_reference as cr, rq3_teststart as rt3
for m in (cs, pm, rc, pl, vh, pc, cr, rt3): importlib.reload(m)
from rga.data.processed import load_processed
_, _, _, TRAIN, VAL, TEST = load_processed(PROC)
HIST_TV = pd.concat([TRAIN, VAL], ignore_index=True)
RECORD = {"dataset": DATASET, "plan_sha256": R3_PLAN_SHA256, "module_sha": R3_MODULE_SHA, "seeds": SEEDS, "n_draws": N_DRAWS,
          "cold_share": rt3.cold_share(TRAIN, VAL, TEST), "runs": {}}
def save():
    (RESULTS / "run_record.json").write_text(json.dumps(RECORD, indent=1, default=float))
print("cold share", RECORD["cold_share"], flush=True); save()
# ---------------- Part 2 (KuaiRand only, fast): Check 3 on the random-exposure log
if DATASET == "kuairand":
    RAWR = sorted(INPUT.rglob("log_random_4_22_to_5_08_1k.csv"))
    assert RAWR, "log_random_4_22_to_5_08_1k.csv not found"
    pairs, TCUT, info = rt3.random_pairs(RAWR[0], PROC)
    RECORD["random_info"] = info; save(); print("random log", info, flush=True)
    assert info["user_share_mapped"] >= 0.95, "fewer than 95% of random-log users map to processed ids"
    HPRE = rt3.pre_history(PROC, TCUT)
    ITEMS_RAW = pd.read_csv(PROC / "items.csv"); ROW = pc.item_rows(ITEMS_RAW)
    COUNTS = {int(k): int(v) for k, v in HPRE.groupby("item_id").size().to_dict().items()}
    it, us = pc.svd_factors(ITEMS_RAW, HPRE); np.save(WORK / "svd_pre.npy", it)
    SC = {"svd64": rt3.sem_scorer(vh.with_window(dr.load_semantics(PROC, WORK / "svd_pre.npy"), HPRE, 3)),
          "mf": rt3.sem_scorer(pc.ScoreSem(item=it, row=ROW, state3=us)),
          "pop": rt3.pop_scorer(COUNTS)}
    for ref in ("minilm_id", "tags"):
        base = dr.load_semantics(PROC, EMBS[ref]); SC[ref] = rt3.sem_scorer(vh.with_window(base, HPRE, 3))
        for kind in ("perm", "gauss"):
            p = pl.make_placebo(EMBS[ref], kind, WORK / f"rx_{ref}_{kind}.npy")
            SC[f"{ref}_{kind}"] = rt3.sem_scorer(vh.with_window(dr.load_semantics(PROC, p), HPRE, 3))
    WARM = set(int(i) for i in HPRE.item_id.unique())
    RECORD["random"] = {"pre_history_rows": int(len(HPRE)), "pre_history_users": int(HPRE.user_id.nunique()),
                        "warm_pair_share": float(pairs.item_id.astype(int).isin(WARM).mean())}
    for setname, keep in (("warm", WARM), ("all", None)):
        t1 = time.time()
        sets = rt3.user_sets(pairs, HPRE, keep)
        tab = rt3.per_user_auc(SC, sets); tab.to_csv(RESULTS / f"random_auc_{setname}.csv.gz", index=False)
        res = rt3.summarize(tab, list(SC))
        RECORD["random"][setname] = {"summary": res, "decision": rt3.decide_random(res)}; save()
        print("random", setname, f"{time.time()-t1:.0f}s", json.dumps(RECORD["random"][setname], default=float)[:3000], flush=True)
# ---------------- Part 1: RQ3 with test-start histories
REFS = {"rid": EMBS["minilm_id"]}
for kind in ("perm", "gauss"):
    REFS[kind] = pl.make_placebo(EMBS["minilm_id"], kind, WORK / f"placebo_{kind}.npy")
if DATASET == "kuairec":
    RECORD["cat"] = cr.make_category_embedding(PROC, WORK / "cat_ochiai.npy"); REFS["cat"] = WORK / "cat_ochiai.npy"
else:
    REFS["tags"] = EMBS["tags"]
CON = {}
for name, path in REFS.items():
    sem_val = dr.load_semantics(PROC, path); sem_test = vh.with_window(sem_val, HIST_TV, 3)
    out = RESULTS / name / "seeds"; out.mkdir(parents=True, exist_ok=True)
    log = []
    for s in SEEDS:
        meta, csvp = out / f"seed_{s}.json", out / f"seed_{s}.csv.gz"
        if meta.is_file():
            log.append(json.loads(meta.read_text())); continue
        t1 = time.time()
        res = rt3.run_seed_ts(by_seed[s], PROC, dr.find_candidates(by_seed[s], REF), s, sem_val, sem_test)
        res.pop("rows").to_csv(csvp, index=False); res["seconds"] = time.time() - t1
        meta.write_text(json.dumps(res, default=float)); log.append(res)
        print(name, s, {k: (v["alpha_max"], v["G-conf"], v["G-acc"]) for k, v in res["selection"].items()}, f"{res['seconds']:.0f}s", flush=True)
    rows = pd.concat([pd.read_csv(out / f"seed_{s}.csv.gz") for s in SEEDS], ignore_index=True)
    sm_ = rc.summary(rows); sm_.to_csv(RESULTS / name / "arm_summary.csv", index=False)
    a = sm_.set_index("arm"); arch = ARCHIVED.set_index("arm")
    chk = {arm: abs(float(a.loc[arm, "ndcg@10_mean"]) - float(arch.loc[arm, "ndcg@10_mean"])) for arm in ("BC", "IQL")}
    print("integrity", name, chk, flush=True); assert max(chk.values()) < 1e-9, "BC/IQL accuracy drift"
    con = rc.contrasts(rows, rt3.FAMILY, n_draws=N_DRAWS); con.to_csv(RESULTS / name / "primary_contrasts.csv", index=False)
    CON[name] = con
    RECORD["runs"][name] = {"log": log, "integrity": chk}
    if name in ("perm", "gauss"):
        RECORD["runs"][name]["decision"] = pl.decision(con, CON["rid"])
        RECORD["runs"][name]["decision_cq"] = pl.decision(con, CON["rid"], measures=("c_q",))
        print("placebo decision", name, RECORD["runs"][name]["decision"]["verdict"], RECORD["runs"][name]["decision_cq"]["verdict"], flush=True)
    save()
    show = [c for c in ["arm", "ndcg@10_mean", "own_mean", "c_q_mean", "c_b_mean", "r_tau_mean", "viol_own_mean", "alpha_mean"] if c in sm_.columns]
    print(sm_[sm_.arm.isin(["BC", "IQL", "PU", "G-conf", "G-acc"])][show].round(4).to_string(index=False))
    print(con.round(5).to_string(index=False), flush=True)
for f in list(RESULTS.glob("emb_*.npy")) + list(WORK.glob("*.npy")):
    f.unlink()
shutil.make_archive(str(WORK / f"rq3_teststart_{DATASET}_results"), "zip", RESULTS)
print("done", f"{time.time()-T0:.0f}s")'''


def notebook(ds: str) -> dict:
    base = bt.notebook(ds)["cells"]
    cut = next(k for k, c in enumerate(base) if c["cell_type"] == "markdown" and c["source"].startswith("## 2."))
    srcs = {n: (HERE / n).read_text(encoding="utf-8") for n in MODULES}
    plan_sha = hashlib.sha256(PLAN.read_bytes()).hexdigest()
    arch = pd.read_csv(ARCHIVE[ds])
    arch = arch[arch.arm.isin(["BC", "IQL"])][["arm", "ndcg@10_mean"]]
    head = bt.md(f"# SALSARec RQ3 with test-start histories: {ds}\n\nProtocol `EXPERIMENT_PLAN_rq3_teststart.md` (SHA-256 "
                 f"`{plan_sha}`). Frozen models; BC and IQL accuracy verified against the archived Part B summary to 1e-9.")
    setup = (f"R3_PLAN_SHA256 = {plan_sha!r}\nR3_MODULE_SHA = {json.dumps({n: bt.norm_sha(s) for n, s in srcs.items()})}\n"
             f"import io\nARCHIVED = pd.read_csv(io.StringIO({arch.to_csv(index=False)!r}))\n"
             "for name, sha in R3_MODULE_SHA.items():\n"
             "    t = Path(name).read_text(encoding='utf-8').replace('\\r\\n', '\\n').rstrip()\n"
             "    assert hashlib.sha256(t.encode('utf-8')).hexdigest() == sha, f'module drift: {name}'")
    cells = [head] + base[1:cut] + [bt.code(f"%%writefile {n}\n" + s) for n, s in srcs.items()] + [
        bt.code(setup), bt.md("## 2. References"), bt.code(bp.EMBED), bt.md("## 3. Analyses"), bt.code(RUN)]
    for c in cells:
        c["id"] = hashlib.sha256(json.dumps(c["source"]).encode()).hexdigest()[:8]
        if c["cell_type"] == "code" and not c["source"].startswith("%%"):
            compile(c["source"], c["id"], "exec")
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out_dir", default="kaggle_rq3_teststart"); a = ap.parse_args()
    for ds, c in bt.CFG.items():
        d = HERE / a.out_dir / ds; d.mkdir(parents=True, exist_ok=True)
        (d / f"rq3_teststart_{ds}.ipynb").write_text(json.dumps(notebook(ds), indent=1), encoding="utf-8")
        (d / "kernel-metadata.json").write_text(json.dumps({
            "id": KERNEL[ds], "title": f"SALSARec {ds} rq3 teststart v1", "code_file": f"rq3_teststart_{ds}.ipynb",
            "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False,
            "enable_internet": c["internet"], "dataset_sources": c["dataset_sources"] + EXTRA_DATA[ds],
            "kernel_sources": c["kernel_sources"], "competition_sources": [], "model_sources": []}, indent=1), encoding="utf-8")
        print(d)


if __name__ == "__main__":
    main()
