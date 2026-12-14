"""Build the Kaggle notebook of EXPERIMENT_PLAN_rq1_rescore.md (KuaiRec).

Reuses the input cells of build_text_notebook.py and the embedding cell of build_pop_matched_notebook.py.
Usage: python build_rq1_rescore_notebook.py --out_dir kaggle_rq1_rescore
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import build_pop_matched_notebook as bp
import build_text_notebook as bt

HERE = Path(__file__).resolve().parent
PLAN = HERE / "EXPERIMENT_PLAN_rq1_rescore.md"
KERNEL = "muhammadkamrancs/salsarec-kuairec-rq1-rescore-v1"
MODULES = ("pop_matched.py", "placebo.py", "validity_hard.py", "positive_control_v2.py", "cat_reference.py", "rq1_rescore.py")

RUN = '''import pop_matched as pm, placebo as pl, validity_hard as vh, positive_control_v2 as pc, cat_reference as cr, rq1_rescore as rr
for m in (pm, pl, vh, pc, cr, rr): importlib.reload(m)
from rga.data.processed import load_processed, seen_items_from_train, popularity_from_train
_, _, _, TRAIN, VAL, TEST = load_processed(PROC)
HIST = pd.concat([TRAIN, VAL], ignore_index=True)
ITEMS_RAW = pd.read_csv(PROC / "items.csv"); ROW = pc.item_rows(ITEMS_RAW)
RECORD = {"plan_sha256": RR_PLAN_SHA256, "module_sha": RR_MODULE_SHA, "seeds": SEEDS}
def save():
    (RESULTS / "run_record.json").write_text(json.dumps(RECORD, indent=1, default=float))
# ---------------- Part 1: re-scoring
RECORD["cat"] = cr.make_category_embedding(PROC, WORK / "cat_ochiai.npy")
pl.make_placebo(EMBS["minilm_id"], "perm", WORK / "placebo_perm.npy")
SEMS = {}
for k, p in {"rid": EMBS["minilm_id"], "cat": WORK / "cat_ochiai.npy", "mml12": EMBS["mml12"], "bgezh": EMBS["bgezh"]}.items():
    s = dr.load_semantics(PROC, p); SEMS[k] = s; SEMS[k + "_ts"] = vh.with_window(s, HIST, 3)
SEMS["perm"] = dr.load_semantics(PROC, WORK / "placebo_perm.npy")
arms = dr.discover_arms(out_roots, DATASET)
arms = arms[(arms.variant == REF) & (arms.kind == "bandit") & arms.algo.isin(list(rr.ALGOS))]
assert len(arms) == 3 * len(SEEDS), len(arms)
frames, recs = [], []
for s in SEEDS:
    t1 = time.time(); lists = {}
    for _, a in arms[arms.seed.astype(int) == s].iterrows():
        scored, rec = rr.score_arm(a.to_dict(), CTX, REF); recs.append(rec)
        assert rec["rank_mismatch"] == 0, rec
        lists[rec["arm"]] = scored
    bc = {u: f for u, (f, r) in lists["BC"].items() if f}
    cands = gv.read_candidates(dr.find_candidates(by_seed[s], REF))
    lists["Retrieval"] = rr.retrieval_lists(cands, CTX, list(lists["BC"].keys()))
    for ref, sem in SEMS.items():
        frames.append(rr.measure(lists, bc, sem, s, ref))
    pd.concat(frames, ignore_index=True).to_csv(RESULTS / "rescore_rows.csv.gz", index=False)
    RECORD["replay"] = recs; save()
    print("seed", s, "replay ok", f"{time.time()-t1:.0f}s", flush=True)
rows = pd.concat(frames, ignore_index=True)
con = rr.contrasts(rows, n_draws=N_DRAWS); con.to_csv(RESULTS / "rescore_contrasts.csv", index=False)
chk = float(con[(con.reference == "rid") & (con.contrast == "EV - BC") & (con.measure == "own")].effect.iloc[0])
RECORD["integrity_ev_bc_rid_own"] = chk; RECORD["integrity_ok"] = bool(abs(chk - 0.013210483965514563) < 1e-6); save()
print("integrity EV-BC own (rid):", chk, RECORD["integrity_ok"], flush=True)
print(con.round(4).to_string(index=False), flush=True)
# ---------------- Part 2: item recency of the test-start positive control (AG)
SEEN_TV = seen_items_from_train(HIST)
COUNTS_TV = {int(k): int(v) for k, v in popularity_from_train(HIST).to_dict().items()}
DAILY = sorted(INPUT.rglob("item_daily_features.csv"))
DAYS = vh.upload_days(DAILY[0], ITEMS_RAW) if DAILY else None
assert DAYS is not None, "item_daily_features.csv not found"
it, us = pc.svd_factors(ITEMS_RAW, HIST); np.save(WORK / "svd_tv.npy", it)
AGS = {"svd64": vh.with_window(dr.load_semantics(PROC, WORK / "svd_tv.npy"), HIST, 3),
       "mf": pc.ScoreSem(item=it, row=ROW, state3=us),
       "minilm_id": SEMS["rid_ts"], "mml12": SEMS["mml12_ts"], "bgezh": SEMS["bgezh_ts"]}
RECORD["AG_teststart"] = {}
for k, sem in AGS.items():
    t1 = time.time(); r = vh.age_pop_auc(sem, TEST, SEEN_TV, COUNTS_TV, DAYS)
    RECORD["AG_teststart"][k] = r; save()
    print("AG teststart", k, round(r["auc"], 4), [round(x, 4) for x in r["ci"]], "age_bal", round(r.get("age_balance_auc", float("nan")), 4),
          "pop_bal", round(r.get("pop_balance_auc", float("nan")), 4), f"{time.time()-t1:.0f}s", flush=True)
for f in list(RESULTS.glob("emb_*.npy")) + list(WORK.glob("*.npy")):
    f.unlink()
shutil.make_archive(str(WORK / "rq1_rescore_kuairec_results"), "zip", RESULTS)
print("done", f"{time.time()-T0:.0f}s")'''


def notebook() -> dict:
    ds = "kuairec"
    base = bt.notebook(ds)["cells"]
    cut = next(k for k, c in enumerate(base) if c["cell_type"] == "markdown" and c["source"].startswith("## 2."))
    srcs = {n: (HERE / n).read_text(encoding="utf-8") for n in MODULES}
    plan_sha = hashlib.sha256(PLAN.read_bytes()).hexdigest()
    head = bt.md(f"# SALSARec RQ1 re-scoring and recency check: {ds}\n\nProtocol `EXPERIMENT_PLAN_rq1_rescore.md` (SHA-256 "
                 f"`{plan_sha}`). Frozen models only; archived lists must replay exactly.")
    cells = [head] + base[1:cut] + [bt.code(f"%%writefile {n}\n" + s) for n, s in srcs.items()] + [
        bt.code(f"RR_PLAN_SHA256 = {plan_sha!r}\nRR_MODULE_SHA = {json.dumps({n: bt.norm_sha(s) for n, s in srcs.items()})}\n"
                "for n, h in RR_MODULE_SHA.items():\n"
                "    t = Path(n).read_text(encoding='utf-8').replace('\\r\\n', '\\n').rstrip()\n"
                "    assert hashlib.sha256(t.encode('utf-8')).hexdigest() == h, n"),
        bt.md("## 2. References"), bt.code(bp.EMBED),
        bt.md("## 3. Re-scoring and recency check"), bt.code(RUN)]
    for c in cells:
        c["id"] = hashlib.sha256(json.dumps(c["source"]).encode()).hexdigest()[:8]
        if c["cell_type"] == "code" and not c["source"].startswith("%%"):
            compile(c["source"], c["id"], "exec")
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out_dir", default="kaggle_rq1_rescore"); a = ap.parse_args()
    c = bt.CFG["kuairec"]
    d = HERE / a.out_dir / "kuairec"; d.mkdir(parents=True, exist_ok=True)
    (d / "rq1_rescore_kuairec.ipynb").write_text(json.dumps(notebook(), indent=1), encoding="utf-8")
    (d / "kernel-metadata.json").write_text(json.dumps({
        "id": KERNEL, "title": "SALSARec kuairec rq1 rescore v1", "code_file": "rq1_rescore_kuairec.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False,
        "enable_internet": c["internet"], "dataset_sources": c["dataset_sources"], "kernel_sources": c["kernel_sources"],
        "competition_sources": [], "model_sources": []}, indent=1), encoding="utf-8")
    print(d)


if __name__ == "__main__":
    main()
