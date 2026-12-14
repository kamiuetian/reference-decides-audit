"""Build the Kaggle notebooks for the real-text (KuaiRec) and tag (KuaiRand) reference study.

Usage: python build_text_notebook.py --out_dir kaggle_text
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
_P = HERE / "EXPERIMENT_PLAN_real_text_reference.md"
PLAN = _P if _P.exists() else HERE.parent / "SALSARec_publication_20261207" / "EXPERIMENT_PLAN_real_text_reference.md"
SEEDS = [101, 211, 307, 419, 523, 631, 743, 857, 967, 1087]
CFG = {
    "kuairec": {"ref": "rq23_kuairec_safeope_safety_iql", "mode": "text",
                "kernel_id": "muhammadkamrancs/salsarec-kuairec-real-text-reference-v1",
                "kernel_sources": ["muhammadkamrancs/salsarec-kuairec-component-ablations-r3",
                                   "muhammadkamrancs/salsarec-kuairec-candidate-ablations-r2"],
                "dataset_sources": ["muhammadkamrancs/salsarec-seeded-code-r2",
                                    "rajandasguptaml/kuairec-fully-observed-recommendation-dataset",
                                    "arashnic/kuairec-recommendation-system-data-density-100"],
                "internet": True},
    "kuairand": {"ref": "rq23_kuairand_confirmatory_top300_qgen", "mode": "tags",
                 "kernel_id": "muhammadjamalahmed/salsarec-kuairand-tag-reference-v1",
                 "kernel_sources": ["muhammadjamalahmed/salsarec-kuairand-component-ablations-r2",
                                    "muhammadjamalahmed/salsarec-kuairand-candidate-ablations-r1"],
                 "dataset_sources": ["muhammadkamrancs/salsarec-seeded-code-r2"], "internet": False},
}
EXPLORE = {"kernel_id": "muhammadkamrancs/salsarec-kuairec-text-explore-v1", "force": "bgezh"}
ENCODERS = {"mml12": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "bgezh": "BAAI/bge-small-zh-v1.5"}


def norm_sha(t):
    return hashlib.sha256(t.replace("\r\n", "\n").rstrip().encode("utf-8")).hexdigest()


def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t}


def code(t):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t}


def notebook(ds, force=None):
    c = CFG[ds]
    srcs = {n: (HERE / n).read_text(encoding="utf-8") for n in ("gate_variants.py", "dense_reference.py", "real_text.py")}
    plan_sha = hashlib.sha256(PLAN.read_bytes()).hexdigest()
    cells = [md(f"# SALSARec {c['mode']} semantic reference: {ds}\n\nProtocol `EXPERIMENT_PLAN_real_text_reference.md` "
                f"(SHA-256 `{plan_sha}`). No model is retrained; the new embeddings are the evaluation/gating reference only.")]
    cells += [code(f"%%writefile {n}\n" + s) for n, s in srcs.items()]
    cells.append(code(f'''import json, os, sys, time, hashlib, shutil
from pathlib import Path
DATASET, REF, MODE = {ds!r}, {c["ref"]!r}, {c["mode"]!r}
SEEDS = {SEEDS}
ENCODERS = {json.dumps(ENCODERS)}
PLAN_SHA256 = {plan_sha!r}
FORCE_REFERENCE = {force!r}
MODULE_SHA = {json.dumps({n: norm_sha(s) for n, s in srcs.items()})}
N_DRAWS = 10_000
RESCORE_ALGOS = {{"behavior_cloning", "iql_tabular", "iql_safety_constrained", "iql_prior_ablation"}}
PRIMARY = {{f"{{REF}}/behavior_cloning", f"{{REF}}/iql_tabular", f"{{REF}}/iql_safety_constrained"}}
INPUT, WORK = Path("/kaggle/input"), Path("/kaggle/working")
RESULTS = WORK / "results" / DATASET
RESULTS.mkdir(parents=True, exist_ok=True)
for name, sha in MODULE_SHA.items():
    t = Path(name).read_text(encoding="utf-8").replace("\\r\\n", "\\n").rstrip()
    assert hashlib.sha256(t.encode("utf-8")).hexdigest() == sha, f"module drift: {{name}}"
T0 = time.time(); print("plan", PLAN_SHA256)'''))
    cells.append(md("## 1. Locate inputs"))
    cells.append(code('''REQUIRED = ("eval/conflict_reference.py", "eval/semantic.py", "eval/metrics.py", "data/processed.py",
            "models/ranker_iql/safety_constrained.py")
def walk_dirs(pred, limit=3000):
    hits = []
    for d, _, _ in os.walk(INPUT):
        p = Path(d)
        if pred(p):
            hits.append(p)
            if len(hits) >= limit: break
    return hits
units = walk_dirs(lambda p: p.name == REF and p.parent.name.startswith("seed_") and (p / "m4/models/ranker_iql_safe.pkl").is_file())
src = [p for p in walk_dirs(lambda p: p.name == "rga" and p.parent.name == "src") if all((p / m).is_file() for m in REQUIRED)]
src.sort(key=lambda p: (not any(str(u).startswith(str(p.parent.parent) + os.sep) for u in units), "repo" in p.parts, len(p.parts)))
sys.path.insert(0, str(src[0].parent))
PROC = [p for p in walk_dirs(lambda p: p.name == DATASET and p.parent.name == "processed" and (p / "splits/test.csv").is_file())][0]
EMB_ID = sorted(INPUT.rglob(f"indices/{DATASET}/llm-st-all-MiniLM-L6-v2/embeddings.npy"), key=lambda p: len(str(p)))[0]
out_roots = sorted({p for p in walk_dirs(lambda p: p.name == DATASET and p.parent.name == "outputs")}, key=lambda p: len(str(p)))
by_seed = {int(u.parent.name.split("_")[1]): u for u in units}
assert all(s in by_seed for s in SEEDS)
CAPTIONS = sorted(INPUT.rglob("kuairec_caption_category.csv")) if MODE == "text" else []
BIG = sorted(INPUT.rglob("big_matrix.csv")) if MODE == "text" else []
print("code", src[0]); print("processed", PROC); print("id-emb", EMB_ID); print("captions", CAPTIONS); print("big_matrix", BIG)
import importlib, numpy as np, pandas as pd
import gate_variants as gv, dense_reference as dr, real_text as rt
ITEMS = pd.read_csv(PROC / "items.csv").sort_values("item_id").reset_index(drop=True)
CTX = dr.load_context(PROC)'''))
    cells.append(md("## 2. C1 build references, C2 validity gate"))
    cells.append(code('''EMBS = {"minilm_id": EMB_ID}
cat = None
if MODE == "text":
    cap = None
    for enc in ("utf-8", "utf-8-sig", "gb18030"):
        try:
            cap = pd.read_csv(CAPTIONS[0], encoding=enc, engine="python", on_bad_lines="skip"); break
        except Exception as e:
            print("read failed", enc, e)
    it = rt.build_item_text(ITEMS, cap)
    cov = {"caption_rows": int(len(cap)), "items": int(len(it)), "items_with_caption_row": float(it["has_caption_row"].mean()),
           "items_with_text": float(it["has_text"].mean()), "caption_columns": list(cap.columns),
           "examples": it.loc[it["has_text"], "text"].head(6).str[:160].tolist()}
    print(json.dumps(cov, ensure_ascii=False, indent=1)); (RESULTS / "c1_coverage.json").write_text(json.dumps(cov, ensure_ascii=False, indent=1), encoding="utf-8")
    assert cov["items_with_text"] >= 0.95, "caption coverage below 95%: stop (plan section 2)"
    for tag, name in ENCODERS.items():
        t1 = time.time(); e = rt.encode_texts(it["text"].fillna("").tolist(), name)
        np.save(RESULTS / f"emb_{tag}.npy", e); EMBS[tag] = RESULTS / f"emb_{tag}.npy"
        print(tag, e.shape, f"{time.time()-t1:.0f}s")
    cat = it.get("first_level_category_name")
else:
    e = rt.tag_embeddings(ITEMS, "tags" if "tags" in ITEMS.columns else "item_features")
    np.save(RESULTS / "emb_tags.npy", e); EMBS["tags"] = RESULTS / "emb_tags.npy"
    print("tag embedding", e.shape, "items with tags", float((np.linalg.norm(e, axis=1) > 0).mean()))
_, _, _, train, _, test = dr.load_processed(PROC) if hasattr(dr, "load_processed") else (None,)*6
from rga.data.processed import load_processed, seen_items_from_train
_, _, _, train, _, test = load_processed(PROC)
SEEN = seen_items_from_train(train)
TESTPOS = {int(u): set(int(i) for i in g["item_id"]) for u, g in test.groupby("user_id")}
SEMS, validity = {}, {}
for tag, path in EMBS.items():
    SEMS[tag] = dr.load_semantics(PROC, path)
    v = {"V2_history_auc": rt.history_auc(SEMS[tag], TESTPOS, SEEN, len(ITEMS))}
    if cat is not None:
        v["V1_category_coherence"] = rt.category_coherence(np.load(path).astype(np.float32), cat)
    validity[tag] = v; print(tag, json.dumps(v))
def passes(v):
    ok = v["V2_history_auc"]["ci"][0] > 0.55
    if "V1_category_coherence" in v:
        c = v["V1_category_coherence"]; ok = ok and c["diff_ci"][0] > 0 and c["ratio"] >= 2.0
    return bool(ok)
cands = ["mml12", "bgezh"] if MODE == "text" else ["tags"]
chosen = next((t for t in cands if passes(validity[t])), None)
FORCE = globals().get("FORCE_REFERENCE")
if FORCE and chosen is None:
    print(f"EXPLORATORY AMENDMENT: validity gate failed; running Parts A/B with {FORCE} (not pre-registered)")
    validity["exploratory_override"] = FORCE; chosen = FORCE
validity["decision"] = {"passes": {t: passes(validity[t]) for t in cands + ["minilm_id"]}, "chosen": chosen}
(RESULTS / "c2_validity.json").write_text(json.dumps(validity, indent=1, default=float))
print("C2 decision:", validity["decision"])'''))
    cells.append(md("## 3. C3 Part A + Part B under the chosen reference (skipped if C2 fails)"))
    cells.append(code('''def run_part_a(sem, tag, arm_filter=None):
    outdir = RESULTS / f"partA_{tag}"; outdir.mkdir(exist_ok=True)
    arms = dr.discover_arms(out_roots, DATASET)
    if arm_filter is not None:
        arms = arms[arms.apply(arm_filter, axis=1)]
    recs = []
    for _, a in arms.iterrows():
        key = hashlib.sha1(a["path"].encode()).hexdigest()[:12]
        if (outdir / f"{key}.json").is_file():
            recs.append(json.loads((outdir / f"{key}.json").read_text())); continue
        df, rec = dr.evaluate_arm(a.to_dict(), sem, CTX, REF, rescore=(a["variant"] == REF and a["algo"] in RESCORE_ALGOS))
        df.to_csv(outdir / f"{key}.csv.gz", index=False); (outdir / f"{key}.json").write_text(json.dumps(rec, default=float)); recs.append(rec)
        if rec["arm"] in PRIMARY and not rec["replay_passed"]:
            raise RuntimeError("primary replay failed " + json.dumps(rec, default=float))
    anch = pd.concat([dr.anchor_rows(gv.read_candidates(dr.find_candidates(by_seed[s], REF)), sem, CTX, s) for s in SEEDS])
    rows = pd.concat([pd.read_csv(p) for p in outdir.glob("*.csv.gz")] + [anch], ignore_index=True)
    dr.arm_table(rows).to_csv(RESULTS / f"partA_{tag}_arm_table.csv", index=False)
    pa = dr.part_a_contrasts(rows, REF, n_draws=N_DRAWS); pa.to_csv(RESULTS / f"partA_{tag}_contrasts.csv", index=False)
    ab = dr.ablation_contrasts(rows, REF, n_draws=N_DRAWS); ab.to_csv(RESULTS / f"partA_{tag}_ablation_contrasts.csv", index=False)
    pd.DataFrame(recs).to_csv(RESULTS / f"partA_{tag}_replay.csv", index=False)
    tab = dr.arm_table(rows)
    keep = tab["arm"].str.startswith((REF + "/", "ANCHOR", "shared_baselines"))
    print(tab[keep][[c for c in ["arm", "c_score_mean", "c_rank_mean", "r_tau_mean", "s_abs_mean"] if c in tab]].round(4).to_string(index=False))
    print(pa.round(5).to_string(index=False)); return rows

def run_part_b(sem, tag):
    log, frames = [], []
    for s in SEEDS:
        res = dr.run_seed_part_b(by_seed[s], PROC, dr.find_candidates(by_seed[s], REF), s, sem)
        frames.append(res.pop("rows")); log.append(res)
        print(f"seed {s}: amax={res['selected_alpha_max_dense']} G-conf={res['G-conf_alpha']} G-acc={res['G-acc_alpha']} prop2={res['prop2_violations']}")
    rb = pd.concat(frames, ignore_index=True); rb.to_csv(RESULTS / f"partB_{tag}_rows.csv.gz", index=False)
    assert rb.loc[rb.arm == "PU", "violation"].fillna(0).sum() == 0
    summ = gv.arm_summary(rb)
    sabs = rb.groupby(["arm", "seed"])["s_abs"].mean().groupby("arm").agg(["mean", "std"]).rename(columns=lambda c: f"s_abs_{c}")
    summ = summ.merge(sabs, left_on="arm", right_index=True, how="left"); summ.to_csv(RESULTS / f"partB_{tag}_summary.csv", index=False)
    gv.analyze(rb, n_draws=N_DRAWS).to_csv(RESULTS / f"partB_{tag}_prespecified.csv", index=False)
    ex = []
    for a, b in (("PU", "BC"), ("PU", "IQL"), ("IQL", "BC")):
        for m in ("ndcg@10", "recall@10", "avg_conflict", "s_abs", "violation"):
            d, _, _ = gv.paired_matrix(rb, a, b, m)
            ex.append({"contrast": f"{a} - {b}", "metric": m, **gv.shared_user_bootstrap(d, n_draws=N_DRAWS)})
    ex = pd.DataFrame(ex); ex["holm_tail"] = gv.holm(ex["tail"].tolist()); ex.to_csv(RESULTS / f"partB_{tag}_policy_contrasts.csv", index=False)
    (RESULTS / f"partB_{tag}_log.json").write_text(json.dumps(log, indent=1, default=float))
    print(summ[summ.arm.isin(["BC", "IQL", "PU", "PU-published-amax", "G-conf", "G-acc"])][["arm", "ndcg@10_mean", "recall@10_mean", "avg_conflict_mean", "s_abs_mean", "violation_mean", "alpha_mean"]].round(5).to_string(index=False))
    print(ex.round(5).to_string(index=False)); return rb

if chosen is not None:
    rows_a = run_part_a(SEMS[chosen], chosen)
    rb = run_part_b(SEMS[chosen], chosen)
    print(f"C3 done ({time.time()-T0:.0f}s)")
else:
    print("C2 failed: semantic question not testable on these data (plan section 3).")'''))
    cells.append(md("## 4. Sensitivity (second encoder, reference arms only) and C4 stricter positives"))
    cells.append(code('''if MODE == "text" and chosen is not None:
    other = "bgezh" if chosen == "mml12" else "mml12"
    if passes(validity[other]):
        run_part_a(SEMS[other], other, arm_filter=lambda a: a["variant"] == REF or a["kind"] == "baseline")
if MODE == "text":  # C4 concerns accuracy, not semantics: run whatever C2 decided
    sp = rt.strict_test_positives(PROC, BIG[0])
    meta = {"match_rate": sp["match_rate"], "join": sp["join"], "users_wr2": len(sp[2.0]), "users_wr1": len(sp[1.0])}
    print(meta); (RESULTS / "c4_meta.json").write_text(json.dumps(meta))
    arms = dr.discover_arms(out_roots, DATASET)
    arms = arms[(arms["variant"] == REF) | (arms["kind"] == "baseline") | (arms["algo"] == "iql_safety_constrained")]
    out = []
    for th in (2.0, 1.0):
        for _, a in arms.iterrows():
            d = rt.strict_accuracy(Path(a["path"]), sp[th])
            if len(d):
                out.append({"threshold": th, "arm": f"{a['variant']}/{a['algo']}", "seed": a["seed"],
                            "ndcg@10": d["ndcg@10"].mean(), "recall@10": d["recall@10"].mean(), "users": len(d)})
    c4 = pd.DataFrame(out); c4.to_csv(RESULTS / "c4_strict_accuracy_by_seed.csv", index=False)
    agg = c4.groupby(["threshold", "arm"])[["ndcg@10", "recall@10"]].agg(["mean", "std"]).round(6)
    agg.to_csv(RESULTS / "c4_strict_accuracy.csv"); print(agg.to_string())
(RESULTS / "run_record.json").write_text(json.dumps({"dataset": DATASET, "plan_sha256": PLAN_SHA256, "module_sha": MODULE_SHA,
    "chosen_reference": chosen, "seeds": SEEDS, "n_draws": N_DRAWS, "seconds": time.time() - T0}, indent=1))
for f in RESULTS.glob("emb_*.npy"):
    f.unlink()  # embeddings are reproducible; keep the output small
shutil.make_archive(str(WORK / f"real_text_{DATASET}_results"), "zip", RESULTS)
print("done", f"{time.time()-T0:.0f}s")'''))
    for cc in cells:
        cc["id"] = hashlib.sha256(json.dumps(cc["source"]).encode()).hexdigest()[:8]
        if cc["cell_type"] == "code" and not cc["source"].startswith("%%"):
            compile(cc["source"], cc["id"], "exec")
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out_dir", default="kaggle_text"); a = ap.parse_args()
    for ds, c in CFG.items():
        d = HERE / a.out_dir / ds; d.mkdir(parents=True, exist_ok=True)
        (d / f"real_text_{ds}.ipynb").write_text(json.dumps(notebook(ds), indent=1), encoding="utf-8")
        (d / "kernel-metadata.json").write_text(json.dumps({
            "id": c["kernel_id"], "title": f"SALSARec {ds} {c['mode']} reference v1", "code_file": f"real_text_{ds}.ipynb",
            "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False,
            "enable_internet": c["internet"], "dataset_sources": c["dataset_sources"], "kernel_sources": c["kernel_sources"],
            "competition_sources": [], "model_sources": []}, indent=1), encoding="utf-8")
        print(d)
    d = HERE / a.out_dir / "kuairec_explore"; d.mkdir(parents=True, exist_ok=True)
    (d / "real_text_kuairec_explore.ipynb").write_text(json.dumps(notebook("kuairec", force=EXPLORE["force"]), indent=1), encoding="utf-8")
    c = CFG["kuairec"]
    (d / "kernel-metadata.json").write_text(json.dumps({
        "id": EXPLORE["kernel_id"], "title": "SALSARec kuairec text explore v1", "code_file": "real_text_kuairec_explore.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False,
        "enable_internet": True, "dataset_sources": c["dataset_sources"], "kernel_sources": c["kernel_sources"],
        "competition_sources": [], "model_sources": []}, indent=1), encoding="utf-8")
    print(d)


if __name__ == "__main__":
    main()
