"""Build Kaggle notebooks for the popularity-matched V2 test (EXPERIMENT_PLAN_pop_matched_v2.md).

Reuses the input-location and embedding steps of build_text_notebook.py unchanged.
Usage: python build_pop_matched_notebook.py --out_dir kaggle_popv2
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import build_text_notebook as bt

HERE = Path(__file__).resolve().parent
PLAN = HERE / "EXPERIMENT_PLAN_pop_matched_v2.md"
KERNEL = {"kuairec": "muhammadkamrancs/salsarec-kuairec-pop-matched-v1",
          "kuairand": "muhammadjamalahmed/salsarec-kuairand-pop-matched-v1"}

EMBED = '''EMBS = {"minilm_id": EMB_ID}
if MODE == "text":
    cap = None
    for enc in ("utf-8", "utf-8-sig", "gb18030"):
        try:
            cap = pd.read_csv(CAPTIONS[0], encoding=enc, engine="python", on_bad_lines="skip"); break
        except Exception as e:
            print("read failed", enc, e)
    it = rt.build_item_text(ITEMS, cap)
    assert float(it["has_text"].mean()) >= 0.95
    for tag, name in ENCODERS.items():
        t1 = time.time(); e = rt.encode_texts(it["text"].fillna("").tolist(), name)
        np.save(RESULTS / f"emb_{tag}.npy", e); EMBS[tag] = RESULTS / f"emb_{tag}.npy"
        print(tag, e.shape, f"{time.time()-t1:.0f}s")
else:
    e = rt.tag_embeddings(ITEMS, "tags" if "tags" in ITEMS.columns else "item_features")
    np.save(RESULTS / "emb_tags.npy", e); EMBS["tags"] = RESULTS / "emb_tags.npy"
print({k: str(v) for k, v in EMBS.items()})'''

RUN = '''import pop_matched as pm
from rga.data.processed import load_processed, seen_items_from_train, popularity_from_train
_, _, _, train, _, test = load_processed(PROC)
SEEN = seen_items_from_train(train)
COUNTS = {int(k): int(v) for k, v in popularity_from_train(train).to_dict().items()}
TESTPOS = {int(u): set(int(i) for i in g["item_id"]) for u, g in test.groupby("user_id")}
out = {"plan_sha256": POP_PLAN_SHA256, "module_sha": POP_MODULE_SHA}
for tag, path in EMBS.items():
    t1 = time.time(); sem = dr.load_semantics(PROC, path)
    r = pm.auc_suite(sem, test, SEEN, COUNTS)
    r["original_v2_recomputed"] = rt.history_auc(sem, TESTPOS, SEEN, len(ITEMS))
    out[tag] = r
    print(tag, f"{time.time()-t1:.0f}s", json.dumps({k: (v["auc"], v["ci"]) if isinstance(v, dict) and "auc" in v else v for k, v in r.items()}))
(RESULTS / "v2_pop_matched.json").write_text(json.dumps(out, indent=1, default=float))
for f in RESULTS.glob("emb_*.npy"):
    f.unlink()
shutil.make_archive(str(WORK / f"pop_matched_{DATASET}_results"), "zip", RESULTS)
print("done", f"{time.time()-T0:.0f}s")'''


def notebook(ds: str) -> dict:
    base = bt.notebook(ds)["cells"]
    cut = next(k for k, c in enumerate(base) if c["cell_type"] == "markdown" and c["source"].startswith("## 2."))
    pm_src = (HERE / "pop_matched.py").read_text(encoding="utf-8")
    plan_sha = hashlib.sha256(PLAN.read_bytes()).hexdigest()
    head = bt.md(f"# SALSARec popularity-matched V2: {ds}\n\nProtocol `EXPERIMENT_PLAN_pop_matched_v2.md` (SHA-256 "
                 f"`{plan_sha}`). Validity test only; no model, list or gate result is touched.")
    cells = [head] + base[1:cut] + [
        bt.code("%%writefile pop_matched.py\n" + pm_src),
        bt.code(f"POP_PLAN_SHA256 = {plan_sha!r}\nPOP_MODULE_SHA = {bt.norm_sha(pm_src)!r}\n"
                "t = Path('pop_matched.py').read_text(encoding='utf-8').replace('\\r\\n', '\\n').rstrip()\n"
                "assert hashlib.sha256(t.encode('utf-8')).hexdigest() == POP_MODULE_SHA"),
        bt.md("## 2. References"), bt.code(EMBED),
        bt.md("## 3. V2 variants"), bt.code(RUN)]
    for c in cells:
        c["id"] = hashlib.sha256(json.dumps(c["source"]).encode()).hexdigest()[:8]
        if c["cell_type"] == "code" and not c["source"].startswith("%%"):
            compile(c["source"], c["id"], "exec")
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out_dir", default="kaggle_popv2"); a = ap.parse_args()
    for ds, c in bt.CFG.items():
        d = HERE / a.out_dir / ds; d.mkdir(parents=True, exist_ok=True)
        (d / f"pop_matched_{ds}.ipynb").write_text(json.dumps(notebook(ds), indent=1), encoding="utf-8")
        (d / "kernel-metadata.json").write_text(json.dumps({
            "id": KERNEL[ds], "title": f"SALSARec {ds} pop matched v1", "code_file": f"pop_matched_{ds}.ipynb",
            "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False,
            "enable_internet": c["internet"], "dataset_sources": c["dataset_sources"], "kernel_sources": c["kernel_sources"],
            "competition_sources": [], "model_sources": []}, indent=1), encoding="utf-8")
        print(d)


if __name__ == "__main__":
    main()
