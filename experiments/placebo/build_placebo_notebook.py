"""Build Kaggle notebooks for the placebo study (EXPERIMENT_PLAN_placebo.md).

Reuses the input cells of build_text_notebook.py and the reference cell of build_pop_matched_notebook.py.
Usage: python build_placebo_notebook.py --out_dir kaggle_placebo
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
PLAN = HERE / "EXPERIMENT_PLAN_placebo.md"
KERNEL = {"kuairec": "muhammadkamrancs/salsarec-kuairec-placebo-v1",
          "kuairand": "muhammadjamalahmed/salsarec-kuairand-placebo-v1"}
ARCHIVE = {"kuairec": HERE / "results_dense_kuairec_v1/full/partB_arm_summary.csv",
           "kuairand": HERE / "results_dense_kuairand_v1/partB_arm_summary.csv"}
MODULES = ("common_score.py", "pop_matched.py", "robust_criterion.py", "placebo.py")

RUN = '''import common_score as cs, pop_matched as pm, robust_criterion as rc, placebo as pl
importlib.reload(cs); importlib.reload(pm); importlib.reload(rc); importlib.reload(pl)
from rga.data.processed import load_processed, seen_items_from_train, popularity_from_train
_, _, _, TRAIN, _, TEST = load_processed(PROC)
SEEN = seen_items_from_train(TRAIN)
COUNTS = {int(k): int(v) for k, v in popularity_from_train(TRAIN).to_dict().items()}
RECORD = {"dataset": DATASET, "plan_sha256": PLC_PLAN_SHA256, "module_sha": PLC_MODULE_SHA, "seeds": SEEDS, "n_draws": N_DRAWS, "runs": {}}
FAM = ((("PU", "G-conf"), ("own", "c_b", "r_tau", "ndcg@10")), (("PU", "G-acc"), ("own", "c_b", "r_tau", "ndcg@10")))
# Part 2 first (fast): fully observed small matrix
if MODE == "text":
    SMALL = sorted(INPUT.rglob("small_matrix.csv"))
    assert SMALL, "small_matrix.csv not found in inputs"
    pairs = pl.small_matrix_pairs(PROC, SMALL[0], seen=SEEN)
    sm = {"small_matrix": str(SMALL[0]), "n_users_with_pairs": len(pairs)}
    for tag in ("minilm_id", "mml12", "bgezh"):
        sem = dr.load_semantics(PROC, EMBS[tag])
        sm[tag] = pl.small_matrix_auc(sem, pairs, COUNTS)
        print("small-matrix V2", tag, sm[tag], flush=True)
    (RESULTS / "small_matrix_v2.json").write_text(json.dumps(sm, indent=1, default=float))
# Part 1: placebo references
for kind in ("perm", "gauss"):
    path = pl.make_placebo(EMBS["minilm_id"], kind, WORK / f"placebo_{kind}.npy")
    sem = dr.load_semantics(PROC, path)
    out = RESULTS / kind / "seeds"; out.mkdir(parents=True, exist_ok=True)
    log = []
    for s in SEEDS:
        meta, csvp = out / f"seed_{s}.json", out / f"seed_{s}.csv.gz"
        if meta.is_file():
            log.append(json.loads(meta.read_text())); continue
        t1 = time.time()
        res = rc.run_seed(by_seed[s], PROC, dr.find_candidates(by_seed[s], REF), s, sem, None, None, with_cal=False)
        res.pop("rows").to_csv(csvp, index=False); res["seconds"] = time.time() - t1
        meta.write_text(json.dumps(res, default=float)); log.append(res)
        print(kind, s, {k: (v["alpha_max"], v["G-conf"], v["G-acc"]) for k, v in res["selection"].items()}, f"{res['seconds']:.0f}s", flush=True)
    rows = pd.concat([pd.read_csv(out / f"seed_{s}.csv.gz") for s in SEEDS], ignore_index=True)
    sm_ = rc.summary(rows); sm_.to_csv(RESULTS / kind / "arm_summary.csv", index=False)
    a = sm_.set_index("arm"); arch = ARCHIVED.set_index("arm")
    chk = {arm: abs(float(a.loc[arm, "ndcg@10_mean"]) - float(arch.loc[arm, "ndcg@10_mean"])) for arm in ("BC", "IQL")}
    print("integrity", kind, chk); assert max(chk.values()) < 1e-9, "BC/IQL accuracy drift"
    prim = rc.contrasts(rows, FAM, n_draws=N_DRAWS); prim.to_csv(RESULTS / kind / "primary_contrasts.csv", index=False)
    show = [c for c in ["arm", "ndcg@10_mean", "own_mean", "c_q_mean", "c_b_mean", "r_tau_mean", "viol_own_mean",
                        "viol_c_b_mean", "viol_r_tau_mean", "alpha_mean"] if c in sm_.columns]
    print(sm_[sm_.arm.isin(["BC", "IQL", "PU", "PU-bin", "G-conf", "G-acc", "PU-Cb", "PU-Rtau"])][show].round(4).to_string(index=False))
    print(prim.round(5).to_string(index=False))
    RECORD["runs"][kind] = {"log": log, "integrity": chk}
(RESULTS / "run_record.json").write_text(json.dumps(RECORD, indent=1, default=float))
for f in list(RESULTS.glob("emb_*.npy")) + list(WORK.glob("placebo_*.npy")):
    f.unlink()
shutil.make_archive(str(WORK / f"placebo_{DATASET}_results"), "zip", RESULTS)
print("done", f"{time.time()-T0:.0f}s")'''


def notebook(ds: str) -> dict:
    base = bt.notebook(ds)["cells"]
    cut = next(k for k, c in enumerate(base) if c["cell_type"] == "markdown" and c["source"].startswith("## 2."))
    srcs = {n: (HERE / n).read_text(encoding="utf-8") for n in MODULES}
    plan_sha = hashlib.sha256(PLAN.read_bytes()).hexdigest()
    arch = pd.read_csv(ARCHIVE[ds])
    arch = arch[arch.arm.isin(["PU", "G-conf", "G-acc", "BC", "IQL"])][["arm", "avg_conflict_mean", "ndcg@10_mean"]]
    head = bt.md(f"# SALSARec placebo study: {ds}\n\nProtocol `EXPERIMENT_PLAN_placebo.md` (SHA-256 `{plan_sha}`). "
                 "Frozen models; BC and IQL accuracy verified against the archived Part B summary to 1e-9.")
    setup = (f"PLC_PLAN_SHA256 = {plan_sha!r}\nPLC_MODULE_SHA = {json.dumps({n: bt.norm_sha(s) for n, s in srcs.items()})}\n"
             f"import io\nARCHIVED = pd.read_csv(io.StringIO({arch.to_csv(index=False)!r}))\n"
             "for name, sha in PLC_MODULE_SHA.items():\n"
             "    t = Path(name).read_text(encoding='utf-8').replace('\\r\\n', '\\n').rstrip()\n"
             "    assert hashlib.sha256(t.encode('utf-8')).hexdigest() == sha, f'module drift: {name}'")
    cells = [head] + base[1:cut] + [bt.code(f"%%writefile {n}\n" + s) for n, s in srcs.items()] + [
        bt.code(setup), bt.md("## 2. References"), bt.code(bp.EMBED), bt.md("## 3. Placebo and small-matrix analyses"), bt.code(RUN)]
    for c in cells:
        c["id"] = hashlib.sha256(json.dumps(c["source"]).encode()).hexdigest()[:8]
        if c["cell_type"] == "code" and not c["source"].startswith("%%"):
            compile(c["source"], c["id"], "exec")
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out_dir", default="kaggle_placebo"); a = ap.parse_args()
    for ds, c in bt.CFG.items():
        d = HERE / a.out_dir / ds; d.mkdir(parents=True, exist_ok=True)
        (d / f"placebo_{ds}.ipynb").write_text(json.dumps(notebook(ds), indent=1), encoding="utf-8")
        (d / "kernel-metadata.json").write_text(json.dumps({
            "id": KERNEL[ds], "title": f"SALSARec {ds} placebo v1", "code_file": f"placebo_{ds}.ipynb",
            "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False,
            "enable_internet": c["internet"], "dataset_sources": c["dataset_sources"], "kernel_sources": c["kernel_sources"],
            "competition_sources": [], "model_sources": []}, indent=1), encoding="utf-8")
        print(d)


if __name__ == "__main__":
    main()
