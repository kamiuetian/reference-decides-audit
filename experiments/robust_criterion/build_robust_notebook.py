"""Build Kaggle notebooks for the robust-criterion study (EXPERIMENT_PLAN_robust_criterion.md).

Reuses the input-location cells of build_text_notebook.py and the reference-building cell of
build_pop_matched_notebook.py unchanged.
Usage: python build_robust_notebook.py --out_dir kaggle_robust
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

import build_text_notebook as bt
import build_pop_matched_notebook as bp

HERE = Path(__file__).resolve().parent
PLAN = HERE / "EXPERIMENT_PLAN_robust_criterion.md"
KERNEL = {"kuairec": "muhammadkamrancs/salsarec-kuairec-robust-criterion-v1",
          "kuairand": "muhammadjamalahmed/salsarec-kuairand-robust-criterion-v1"}
ARCHIVE = {"kuairec": HERE / "results_dense_kuairec_v1/full/partB_arm_summary.csv",
           "kuairand": HERE / "results_dense_kuairand_v1/partB_arm_summary.csv"}
MODULES = ("common_score.py", "pop_matched.py", "robust_criterion.py")

RUN = '''import io
import common_score as cs, pop_matched as pm, robust_criterion as rc
importlib.reload(cs); importlib.reload(pm); importlib.reload(rc)
from rga.data.processed import load_processed, seen_items_from_train, popularity_from_train
_, _, _, TRAIN, _, TEST = load_processed(PROC)
REFS = {"rid": EMBS["minilm_id"]}
if MODE != "text":
    REFS["tag"] = EMBS["tags"]
CAT_OF = P_HIST = None
if MODE == "text":
    c = it["first_level_category_name"]
    CAT_OF = {int(i): str(v).strip() for i, v in zip(it["item_id"], c)
              if isinstance(v, str) and v.strip() and v.strip().upper() not in ("UNKNOWN", "NAN", "NONE")}
    P_HIST = rc.history_distributions(TRAIN, CAT_OF)
    print("items with category", len(CAT_OF), "/", len(it), "users with history dist", len(P_HIST), "categories", len(set(CAT_OF.values())))
RECORD = {"dataset": DATASET, "plan_sha256": ROB_PLAN_SHA256, "module_sha": ROB_MODULE_SHA, "seeds": SEEDS, "n_draws": N_DRAWS, "runs": {}}
for name, path in REFS.items():
    sem = dr.load_semantics(PROC, path)
    out = RESULTS / name / "seeds"; out.mkdir(parents=True, exist_ok=True)
    log = []
    for s in SEEDS:
        meta, csvp = out / f"seed_{s}.json", out / f"seed_{s}.csv.gz"
        if meta.is_file():
            log.append(json.loads(meta.read_text())); continue
        t1 = time.time()
        res = rc.run_seed(by_seed[s], PROC, dr.find_candidates(by_seed[s], REF), s, sem, CAT_OF, P_HIST, with_cal=(name == "rid"))
        res.pop("rows").to_csv(csvp, index=False); res["seconds"] = time.time() - t1
        meta.write_text(json.dumps(res, default=float)); log.append(res)
        print(name, s, {k: (v["alpha_max"], v["G-conf"], v["G-acc"]) for k, v in res["selection"].items()}, f"{res['seconds']:.0f}s", flush=True)
    rows = pd.concat([pd.read_csv(out / f"seed_{s}.csv.gz") for s in SEEDS], ignore_index=True)
    if name == "rid":
        rp = rc.replay_against_archive(rows, ARCHIVED); rp.to_csv(RESULTS / name / "replay_check.csv", index=False)
        print(rp.to_string(index=False))
        assert rp["passed"].all(), "integrity check failed"
        fam = rc.F1 + (rc.F2 if MODE == "text" else ())
    else:
        fam = rc.F3
    prim = rc.contrasts(rows, fam, n_draws=N_DRAWS); prim.to_csv(RESULTS / name / "primary_contrasts.csv", index=False)
    sec = rc.contrasts(rows, rc.SECONDARY + (rc.F1 if name == "tag" else ()), n_draws=N_DRAWS)
    sec.to_csv(RESULTS / name / "secondary_contrasts.csv", index=False)
    sm = rc.summary(rows); sm.to_csv(RESULTS / name / "arm_summary.csv", index=False)
    show = [c for c in ["arm", "ndcg@10_mean", "own_mean", "c_q_mean", "c_b_mean", "r_tau_mean", "kl_mean", "viol_own_mean",
                        "viol_c_b_mean", "viol_r_tau_mean", "viol_kl_mean", "alpha_mean"] if c in sm.columns]
    main_arms = ["BC", "IQL", "PU", "PU-bin", "G-conf", "G-acc", "PU-Cb", "G-conf-Cb", "G-acc-Cb", "PU-Rtau", "G-conf-Rtau", "G-acc-Rtau"]
    print(sm.set_index("arm").loc[main_arms].reset_index()[show].round(4).to_string(index=False))
    print(sm[sm.arm.str.startswith("Cal-grid")][[c for c in show if c in sm.columns]].round(4).to_string(index=False))
    print(prim.round(5).to_string(index=False)); print(sec.round(5).to_string(index=False))
    RECORD["runs"][name] = {"log": log}
if MODE == "text":
    st = rt.strict_test_positives(PROC, BIG[0])
    pos = st[2.0]
    pairs = {(u, i) for u, s in pos.items() for i in s}
    tdf = TEST[[(int(u), int(i)) in pairs for u, i in zip(TEST["user_id"], TEST["item_id"])]]
    SEEN = seen_items_from_train(TRAIN)
    COUNTS = {int(k): int(v) for k, v in popularity_from_train(TRAIN).to_dict().items()}
    v2 = {"join": st["join"], "match_rate": st["match_rate"], "n_users": len(pos), "n_pairs": len(pairs)}
    for tag in ("minilm_id", "mml12", "bgezh"):
        sem = dr.load_semantics(PROC, EMBS[tag])
        r = pm.auc_suite(sem, tdf, SEEN, COUNTS)
        r["V2_random_strict"] = rt.history_auc(sem, pos, SEEN, len(ITEMS))
        v2[tag] = r
        print("strict V2", tag, json.dumps({k: (v["auc"], v["ci"]) for k, v in r.items() if isinstance(v, dict) and "auc" in v}), flush=True)
    (RESULTS / "v2_strict.json").write_text(json.dumps(v2, indent=1, default=float))
(RESULTS / "run_record.json").write_text(json.dumps(RECORD, indent=1, default=float))
for f in RESULTS.glob("emb_*.npy"):
    f.unlink()
shutil.make_archive(str(WORK / f"robust_{DATASET}_results"), "zip", RESULTS)
print("done", f"{time.time()-T0:.0f}s")'''


def notebook(ds: str) -> dict:
    base = bt.notebook(ds)["cells"]
    cut = next(k for k, c in enumerate(base) if c["cell_type"] == "markdown" and c["source"].startswith("## 2."))
    srcs = {n: (HERE / n).read_text(encoding="utf-8") for n in MODULES}
    plan_sha = hashlib.sha256(PLAN.read_bytes()).hexdigest()
    arch = pd.read_csv(ARCHIVE[ds])
    arch = arch[arch.arm.isin(["PU", "G-conf", "G-acc", "BC", "IQL"])][["arm", "avg_conflict_mean", "ndcg@10_mean"]]
    head = bt.md(f"# SALSARec robust-criterion study: {ds}\n\nProtocol `EXPERIMENT_PLAN_robust_criterion.md` (SHA-256 "
                 f"`{plan_sha}`). Frozen models; R_ID selections verified against the archived Part B summary to 1e-9.")
    setup = (f"ROB_PLAN_SHA256 = {plan_sha!r}\nROB_MODULE_SHA = {json.dumps({n: bt.norm_sha(s) for n, s in srcs.items()})}\n"
             f"import io\nARCHIVED = pd.read_csv(io.StringIO({arch.to_csv(index=False)!r}))\n"
             "for name, sha in ROB_MODULE_SHA.items():\n"
             "    t = Path(name).read_text(encoding='utf-8').replace('\\r\\n', '\\n').rstrip()\n"
             "    assert hashlib.sha256(t.encode('utf-8')).hexdigest() == sha, f'module drift: {name}'")
    cells = [head] + base[1:cut] + [bt.code(f"%%writefile {n}\n" + s) for n, s in srcs.items()] + [
        bt.code(setup), bt.md("## 2. References"), bt.code(bp.EMBED), bt.md("## 3. Robust-criterion analyses"), bt.code(RUN)]
    for c in cells:
        c["id"] = hashlib.sha256(json.dumps(c["source"]).encode()).hexdigest()[:8]
        if c["cell_type"] == "code" and not c["source"].startswith("%%"):
            compile(c["source"], c["id"], "exec")
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out_dir", default="kaggle_robust"); a = ap.parse_args()
    for ds, c in bt.CFG.items():
        d = HERE / a.out_dir / ds; d.mkdir(parents=True, exist_ok=True)
        (d / f"robust_{ds}.ipynb").write_text(json.dumps(notebook(ds), indent=1), encoding="utf-8")
        (d / "kernel-metadata.json").write_text(json.dumps({
            "id": KERNEL[ds], "title": f"SALSARec {ds} robust criterion v1", "code_file": f"robust_{ds}.ipynb",
            "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False,
            "enable_internet": c["internet"], "dataset_sources": c["dataset_sources"], "kernel_sources": c["kernel_sources"],
            "competition_sources": [], "model_sources": []}, indent=1), encoding="utf-8")
        print(d)


if __name__ == "__main__":
    main()
