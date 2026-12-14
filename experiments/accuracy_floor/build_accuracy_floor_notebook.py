"""Build the Kaggle notebooks of EXPERIMENT_PLAN_accuracy_floor.md (KuaiRec, KuaiRand).

Reuses the input-location cells of build_text_notebook.py (up to section 2).
Usage: python build_accuracy_floor_notebook.py --out_dir kaggle_accuracy_floor
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import build_text_notebook as bt

HERE = Path(__file__).resolve().parent
PLAN = HERE / "EXPERIMENT_PLAN_accuracy_floor.md"
KERNEL = {"kuairec": "muhammadkamrancs/salsarec-kuairec-accuracy-floor-v1",
          "kuairand": "muhammadjamalahmed/salsarec-kuairand-accuracy-floor-v1"}
MODULES = ("accuracy_floor.py", "positive_control_v2.py")

RUN = '''import accuracy_floor as af, positive_control_v2 as pc
importlib.reload(af); importlib.reload(pc)
from rga.data.processed import load_processed, popularity_from_train
_, _, _, TRAIN, _, TEST = load_processed(PROC)
COUNTS = {int(k): int(v) for k, v in popularity_from_train(TRAIN).to_dict().items()}
ITEMS_RAW = pd.read_csv(PROC / "items.csv")
ITEM_IDS = ITEMS_RAW.sort_values("item_id")["item_id"].astype(int).tolist()
it, us = pc.svd_factors(ITEMS_RAW, TRAIN)
print("items", len(ITEM_IDS), "test users", TEST.user_id.nunique(), flush=True)
rows = []
for s in SEEDS:
    t1 = time.time()
    cp = dr.find_candidates(by_seed[s], REF); assert cp is not None, s
    r = af.floor_seed(gv.read_candidates(cp), TRAIN, TEST, ITEM_IDS, COUNTS, it, us, s)
    r.to_csv(RESULTS / f"floor_seed_{s}.csv.gz", index=False); rows.append(r)
    print(s, "pool", round(r.pool_size.mean(), 1), "pos_in_pool", round(r.pos_in_pool.mean(), 4),
          {c.split("|")[0]: round(r[c].mean(), 5) for c in r.columns if c.endswith("ndcg@10")}, f"{time.time()-t1:.0f}s", flush=True)
summ = af.summarise(pd.concat(rows, ignore_index=True))
summ.to_csv(RESULTS / "floor_summary.csv", index=False)
(RESULTS / "run_record.json").write_text(json.dumps({"dataset": DATASET, "plan_sha256": AF_PLAN_SHA256, "module_sha": AF_MODULE_SHA,
    "seeds": SEEDS, "n_items": len(ITEM_IDS)}, indent=1))
print(summ.round(5).to_string(index=False))
shutil.make_archive(str(WORK / f"floor_{DATASET}_results"), "zip", RESULTS)
print("done", f"{time.time()-T0:.0f}s")'''


def notebook(ds: str) -> dict:
    base = bt.notebook(ds)["cells"]
    cut = next(k for k, c in enumerate(base) if c["cell_type"] == "markdown" and c["source"].startswith("## 2."))
    srcs = {n: (HERE / n).read_text(encoding="utf-8") for n in MODULES}
    plan_sha = hashlib.sha256(PLAN.read_bytes()).hexdigest()
    head = bt.md(f"# SALSARec accuracy floor: {ds}\n\nProtocol `EXPERIMENT_PLAN_accuracy_floor.md` (SHA-256 `{plan_sha}`). "
                 "No pipeline model is used; candidate pools and splits as in the gate runs.")
    cells = [head] + base[1:cut] + [bt.code(f"%%writefile {n}\n" + s) for n, s in srcs.items()] + [
        bt.code(f"AF_PLAN_SHA256 = {plan_sha!r}\nAF_MODULE_SHA = {json.dumps({n: bt.norm_sha(s) for n, s in srcs.items()})}\n"
                "import importlib\nfor n, h in AF_MODULE_SHA.items():\n"
                "    t = Path(n).read_text(encoding='utf-8').replace('\\r\\n', '\\n').rstrip()\n"
                "    assert hashlib.sha256(t.encode('utf-8')).hexdigest() == h, n"),
        bt.md("## 2. Floor and ceiling"), bt.code(RUN)]
    for c in cells:
        c["id"] = hashlib.sha256(json.dumps(c["source"]).encode()).hexdigest()[:8]
        if c["cell_type"] == "code" and not c["source"].startswith("%%"):
            compile(c["source"], c["id"], "exec")
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out_dir", default="kaggle_accuracy_floor"); a = ap.parse_args()
    for ds, c in bt.CFG.items():
        d = HERE / a.out_dir / ds; d.mkdir(parents=True, exist_ok=True)
        (d / f"floor_{ds}.ipynb").write_text(json.dumps(notebook(ds), indent=1), encoding="utf-8")
        (d / "kernel-metadata.json").write_text(json.dumps({
            "id": KERNEL[ds], "title": f"SALSARec {ds} accuracy floor v1", "code_file": f"floor_{ds}.ipynb",
            "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False,
            "enable_internet": c["internet"], "dataset_sources": c["dataset_sources"], "kernel_sources": c["kernel_sources"],
            "competition_sources": [], "model_sources": []}, indent=1), encoding="utf-8")
        print(d)


if __name__ == "__main__":
    main()
