"""Build the Kaggle notebook for the category-overlap reference study (EXPERIMENT_PLAN_cat_reference.md), KuaiRec.

Reuses build_placebo_notebook.notebook (inputs, module integrity, archived BC/IQL check, embeddings cell) with a
different run cell. Usage: python build_cat_reference_notebook.py --out_dir kaggle_cat_reference
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import build_placebo_notebook as bpl
import build_text_notebook as bt

HERE = Path(__file__).resolve().parent
KERNEL = "muhammadkamrancs/salsarec-kuairec-catref-v1"

RUN = '''import common_score as cs, pop_matched as pm, robust_criterion as rc, placebo as pl, cat_reference as cr
importlib.reload(cs); importlib.reload(pm); importlib.reload(rc); importlib.reload(pl); importlib.reload(cr)
RECORD = {"dataset": DATASET, "plan_sha256": PLC_PLAN_SHA256, "module_sha": PLC_MODULE_SHA, "seeds": SEEDS, "n_draws": N_DRAWS, "runs": {}}
FAM = ((("PU", "G-conf"), ("own", "c_b", "r_tau", "ndcg@10")), (("PU", "G-acc"), ("own", "c_b", "r_tau", "ndcg@10")))
info = cr.make_category_embedding(PROC, WORK / "cat_ochiai.npy"); print("R_cat", info, flush=True)
RECORD["reference"] = info
sem = dr.load_semantics(PROC, WORK / "cat_ochiai.npy")
for kind in ("cat",):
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
    print(sm_[sm_.arm.isin(["BC", "IQL", "PU", "PU-bin", "G-conf", "G-acc", "G-grid@1.00"])][show].round(4).to_string(index=False))
    print(prim.round(5).to_string(index=False))
    RECORD["runs"][kind] = {"log": log, "integrity": chk}
(RESULTS / "run_record.json").write_text(json.dumps(RECORD, indent=1, default=float))
for f in list(RESULTS.glob("emb_*.npy")) + list(WORK.glob("cat_*.npy")):
    f.unlink()
shutil.make_archive(str(WORK / f"catref_{DATASET}_results"), "zip", RESULTS)
print("done", f"{time.time()-T0:.0f}s")'''


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out_dir", default="kaggle_cat_reference"); a = ap.parse_args()
    bpl.RUN = RUN
    bpl.MODULES = bpl.MODULES + ("cat_reference.py",)
    bpl.PLAN = HERE / "EXPERIMENT_PLAN_cat_reference.md"
    ds = "kuairec"
    nb = bpl.notebook(ds)
    nb["cells"][0]["source"] = nb["cells"][0]["source"].replace("placebo study", "category-overlap reference study").replace(
        "EXPERIMENT_PLAN_placebo.md", "EXPERIMENT_PLAN_cat_reference.md")
    c = bt.CFG[ds]
    d = HERE / a.out_dir / ds; d.mkdir(parents=True, exist_ok=True)
    (d / "catref_kuairec.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
    (d / "kernel-metadata.json").write_text(json.dumps({
        "id": KERNEL, "title": "SALSARec kuairec catref v1", "code_file": "catref_kuairec.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False,
        "enable_internet": c["internet"], "dataset_sources": c["dataset_sources"], "kernel_sources": c["kernel_sources"],
        "competition_sources": [], "model_sources": []}, indent=1), encoding="utf-8")
    print(d)


if __name__ == "__main__":
    main()
