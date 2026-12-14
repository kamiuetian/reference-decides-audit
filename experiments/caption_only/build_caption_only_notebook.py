"""Build the KuaiRec caption-only validity notebook (EXPERIMENT_PLAN_caption_only.md).
Usage: python build_caption_only_notebook.py --out_dir kaggle_caption_only
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import build_text_notebook as bt

HERE = Path(__file__).resolve().parent
PLAN = HERE / "EXPERIMENT_PLAN_caption_only.md"
KERNEL = "muhammadkamrancs/salsarec-kuairec-caption-only-v1"
MODULES = ("pop_matched.py", "placebo.py", "caption_only.py")

RUN = '''import pop_matched as pm, placebo as pl, caption_only as co
importlib.reload(pm); importlib.reload(pl); importlib.reload(co)
from rga.data.processed import load_processed, seen_items_from_train, popularity_from_train
_, _, _, TRAIN, _, TEST = load_processed(PROC)
SEEN = seen_items_from_train(TRAIN)
COUNTS = {int(k): int(v) for k, v in popularity_from_train(TRAIN).to_dict().items()}
cap = None
for enc in ("utf-8", "utf-8-sig", "gb18030"):
    try:
        cap = pd.read_csv(CAPTIONS[0], encoding=enc, engine="python", on_bad_lines="skip"); break
    except Exception as e:
        print("read failed", enc, e)
it = co.caption_only_text(ITEMS, cap)
full = rt.build_item_text(ITEMS, cap)
cat = full["first_level_category_name"].where(it["has_text"].values) if "first_level_category_name" in full.columns else None
out = {"plan_sha256": CO_PLAN_SHA256, "module_sha": CO_MODULE_SHA, "coverage_caption_only": float(it["has_text"].mean()),
       "example_texts": it.loc[it["has_text"], "text"].head(5).tolist()}
print("coverage", out["coverage_caption_only"]); print(json.dumps(out["example_texts"]))
SMALL = sorted(INPUT.rglob("small_matrix.csv")); assert SMALL
pairs = pl.small_matrix_pairs(PROC, SMALL[0], seen=SEEN)
for tag, name in ENCODERS.items():
    t1 = time.time(); e = rt.encode_texts(it["text"].fillna("").tolist(), name)
    p = WORK / f"caponly_{tag}.npy"; np.save(p, e)
    sem = dr.load_semantics(PROC, p)
    r = {"V1": rt.category_coherence(e, cat), "V2_suite": pm.auc_suite(sem, TEST, SEEN, COUNTS),
         "small_matrix": pl.small_matrix_auc(sem, pairs, COUNTS), "seconds": time.time() - t1}
    out[tag] = r
    print(tag, json.dumps({"V1": (r["V1"]["precision"] if "precision" in r["V1"] else r["V1"]), "A": r["V2_suite"]["A"], "R": r["V2_suite"]["R"],
                           "small": r["small_matrix"]}, default=float), flush=True)
    p.unlink()
(RESULTS / "caption_only.json").write_text(json.dumps(out, indent=1, default=float))
print("done", f"{time.time()-T0:.0f}s")'''


def notebook() -> dict:
    base = bt.notebook("kuairec")["cells"]
    cut = next(k for k, c in enumerate(base) if c["cell_type"] == "markdown" and c["source"].startswith("## 2."))
    srcs = {n: (HERE / n).read_text(encoding="utf-8") for n in MODULES}
    plan_sha = hashlib.sha256(PLAN.read_bytes()).hexdigest()
    head = bt.md(f"# SALSARec caption-only validity: kuairec\n\nProtocol `EXPERIMENT_PLAN_caption_only.md` (SHA-256 `{plan_sha}`).")
    setup = (f"CO_PLAN_SHA256 = {plan_sha!r}\nCO_MODULE_SHA = {json.dumps({n: bt.norm_sha(s) for n, s in srcs.items()})}\n"
             "for name, sha in CO_MODULE_SHA.items():\n"
             "    t = Path(name).read_text(encoding='utf-8').replace('\\r\\n', '\\n').rstrip()\n"
             "    assert hashlib.sha256(t.encode('utf-8')).hexdigest() == sha, f'module drift: {name}'")
    cells = [head] + base[1:cut] + [bt.code(f"%%writefile {n}\n" + s) for n, s in srcs.items()] + [
        bt.code(setup), bt.md("## 2. Caption-only validity"), bt.code(RUN)]
    for c in cells:
        c["id"] = hashlib.sha256(json.dumps(c["source"]).encode()).hexdigest()[:8]
        if c["cell_type"] == "code" and not c["source"].startswith("%%"):
            compile(c["source"], c["id"], "exec")
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out_dir", default="kaggle_caption_only"); a = ap.parse_args()
    c = bt.CFG["kuairec"]
    d = HERE / a.out_dir / "kuairec"; d.mkdir(parents=True, exist_ok=True)
    (d / "caption_only_kuairec.ipynb").write_text(json.dumps(notebook(), indent=1), encoding="utf-8")
    (d / "kernel-metadata.json").write_text(json.dumps({
        "id": KERNEL, "title": "SALSARec kuairec caption only v1", "code_file": "caption_only_kuairec.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False,
        "enable_internet": c["internet"], "dataset_sources": c["dataset_sources"], "kernel_sources": c["kernel_sources"],
        "competition_sources": [], "model_sources": []}, indent=1), encoding="utf-8")
    print(d)


if __name__ == "__main__":
    main()
