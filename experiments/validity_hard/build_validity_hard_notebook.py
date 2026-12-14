"""Build the Kaggle notebook for the validity-hardening study (EXPERIMENT_PLAN_validity_hard.md), KuaiRec only.

Reuses the input-location cells of build_text_notebook.py and the embedding cell of build_pop_matched_notebook.py.
Usage: python build_validity_hard_notebook.py --out_dir kaggle_validity_hard
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import build_text_notebook as bt
import build_pop_matched_notebook as bp

HERE = Path(__file__).resolve().parent
PLAN = HERE / "EXPERIMENT_PLAN_validity_hard.md"
KERNEL = "muhammadkamrancs/salsarec-kuairec-validity-hard-v1"
MODULES = ("pop_matched.py", "placebo.py", "validity_hard.py")

RUN = '''import pop_matched as pm, placebo as pl, validity_hard as vh
importlib.reload(pm); importlib.reload(pl); importlib.reload(vh)
from rga.data.processed import load_processed, seen_items_from_train, popularity_from_train
_, _, _, TRAIN, _, TEST = load_processed(PROC)
SEEN = seen_items_from_train(TRAIN)
COUNTS = {int(k): int(v) for k, v in popularity_from_train(TRAIN).to_dict().items()}
ITEMS_RAW = pd.read_csv(PROC / "items.csv")
e = vh.svd_item_embeddings(ITEMS_RAW, TRAIN); np.save(RESULTS / "emb_svd64.npy", e); EMBS["svd64"] = RESULTS / "emb_svd64.npy"
print("svd64", e.shape, "zero rows", int((np.linalg.norm(e, axis=1) == 0).sum()))
SMALL = sorted(INPUT.rglob("small_matrix.csv")); assert SMALL, "small_matrix.csv not found"
DAILY = sorted(INPUT.rglob("item_daily_features.csv"))
DAYS = vh.upload_days(DAILY[0], ITEMS_RAW) if DAILY else None
print("item_daily_features", DAILY[:1], "items with upload date", None if DAYS is None else len(DAYS))
SM_PAIRS = pl.small_matrix_pairs(PROC, SMALL[0], seen=SEEN)
SMD_PAIRS, LOGDUR = vh.duration_stratified_pairs(PROC, SMALL[0], SEEN)
out = {"plan_sha256": VH_PLAN_SHA256, "module_sha": VH_MODULE_SHA, "n_users_sm": len(SM_PAIRS), "n_users_smd": len(SMD_PAIRS),
       "smd_duration_balance": vh.duration_balance(SMD_PAIRS, LOGDUR), "age_available": DAYS is not None}
for tag in ("svd64", "minilm_id", "mml12", "bgezh"):
    t1 = time.time(); base = dr.load_semantics(PROC, EMBS[tag]); r = {}
    for w in vh.WINDOWS:
        sem = vh.with_window(base, TRAIN, w)
        s = pm.auc_suite(sem, TEST, SEEN, COUNTS)
        r["w" + ("all" if w is None else str(w))] = {k: s[k] for k in ("R", "A", "B", "P1", "P2") if k in s}
        print(tag, w, {k: (round(v["auc"], 4), [round(x, 4) for x in v["ci"]]) for k, v in r["w" + ("all" if w is None else str(w))].items()}, flush=True)
    sem3 = vh.with_window(base, TRAIN, 3)
    r["AG"] = vh.age_pop_auc(sem3, TEST, SEEN, COUNTS, DAYS) if DAYS is not None else None
    r["SM"] = pl.small_matrix_auc(sem3, SM_PAIRS, COUNTS)
    r["SMD"] = pl.small_matrix_auc(sem3, SMD_PAIRS, COUNTS)
    out[tag] = r
    print(tag, "AG", None if r["AG"] is None else (r["AG"]["auc"], r["AG"]["ci"], r["AG"]["age_balance_auc"]),
          "SM", (r["SM"]["auc"], r["SM"]["ci"]), "SMD", (r["SMD"]["auc"], r["SMD"]["ci"]), f"{time.time()-t1:.0f}s", flush=True)
    (RESULTS / "validity_hard.json").write_text(json.dumps(out, indent=1, default=float))
out["decision"] = vh.decide(out); print(json.dumps(out["decision"], indent=1))
(RESULTS / "validity_hard.json").write_text(json.dumps(out, indent=1, default=float))
for f in RESULTS.glob("emb_*.npy"):
    f.unlink()
shutil.make_archive(str(WORK / "validity_hard_kuairec_results"), "zip", RESULTS)
print("done", f"{time.time()-T0:.0f}s")'''


def notebook() -> dict:
    ds = "kuairec"
    base = bt.notebook(ds)["cells"]
    cut = next(k for k, c in enumerate(base) if c["cell_type"] == "markdown" and c["source"].startswith("## 2."))
    srcs = {n: (HERE / n).read_text(encoding="utf-8") for n in MODULES}
    plan_sha = hashlib.sha256(PLAN.read_bytes()).hexdigest()
    head = bt.md(f"# SALSARec validity hardening: {ds}\n\nProtocol `EXPERIMENT_PLAN_validity_hard.md` (SHA-256 "
                 f"`{plan_sha}`). Validity tests only; no model, list or gate result is touched.")
    cells = [head] + base[1:cut] + [bt.code(f"%%writefile {n}\n" + s) for n, s in srcs.items()] + [
        bt.code(f"VH_PLAN_SHA256 = {plan_sha!r}\nVH_MODULE_SHA = {json.dumps({n: bt.norm_sha(s) for n, s in srcs.items()})}\n"
                "for n, h in VH_MODULE_SHA.items():\n"
                "    t = Path(n).read_text(encoding='utf-8').replace('\\r\\n', '\\n').rstrip()\n"
                "    assert hashlib.sha256(t.encode('utf-8')).hexdigest() == h, n"),
        bt.md("## 2. References"), bt.code(bp.EMBED),
        bt.md("## 3. Validity variants"), bt.code(RUN)]
    for c in cells:
        c["id"] = hashlib.sha256(json.dumps(c["source"]).encode()).hexdigest()[:8]
        if c["cell_type"] == "code" and not c["source"].startswith("%%"):
            compile(c["source"], c["id"], "exec")
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out_dir", default="kaggle_validity_hard"); a = ap.parse_args()
    c = bt.CFG["kuairec"]
    d = HERE / a.out_dir / "kuairec"; d.mkdir(parents=True, exist_ok=True)
    (d / "validity_hard_kuairec.ipynb").write_text(json.dumps(notebook(), indent=1), encoding="utf-8")
    (d / "kernel-metadata.json").write_text(json.dumps({
        "id": KERNEL, "title": "SALSARec kuairec validity hard v1", "code_file": "validity_hard_kuairec.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False,
        "enable_internet": c["internet"], "dataset_sources": c["dataset_sources"], "kernel_sources": c["kernel_sources"],
        "competition_sources": [], "model_sources": []}, indent=1), encoding="utf-8")
    print(d)


if __name__ == "__main__":
    main()
