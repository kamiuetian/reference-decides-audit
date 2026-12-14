"""Build the Kaggle notebooks for the dense-reference experiments (Parts A and B), one per dataset.

Usage:  python build_dense_notebook.py --out_dir kaggle_dense
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
_PLAN_LOCAL = HERE / "EXPERIMENT_PLAN_dense_reference.md"
PLAN = _PLAN_LOCAL if _PLAN_LOCAL.exists() else HERE.parent / "SALSARec_publication_20261207" / "EXPERIMENT_PLAN_dense_reference.md"

DATASETS = {
    "kuairec": {
        "reference_variant": "rq23_kuairec_safeope_safety_iql",
        "kernel_id": "muhammadkamrancs/salsarec-kuairec-dense-reference-v1",
        "kernel_sources": ["muhammadkamrancs/salsarec-kuairec-component-ablations-r3",
                           "muhammadkamrancs/salsarec-kuairec-candidate-ablations-r2"],
        "dataset_sources": ["muhammadkamrancs/salsarec-seeded-code-r2"],
    },
    "kuairand": {
        "reference_variant": "rq23_kuairand_confirmatory_top300_qgen",
        "kernel_id": "muhammadjamalahmed/salsarec-kuairand-dense-reference-v1",
        "kernel_sources": ["muhammadjamalahmed/salsarec-kuairand-component-ablations-r2",
                           "muhammadjamalahmed/salsarec-kuairand-candidate-ablations-r1"],
        "dataset_sources": ["muhammadkamrancs/salsarec-seeded-code-r2"],
    },
}
SEEDS = [101, 211, 307, 419, 523, 631, 743, 857, 967, 1087]


def norm_sha(text: str) -> str:
    return hashlib.sha256(text.replace("\r\n", "\n").rstrip().encode("utf-8")).hexdigest()


def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t}


def code(t):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t}


def notebook(ds: str) -> dict:
    cfg = DATASETS[ds]
    gv_src = (HERE / "gate_variants.py").read_text(encoding="utf-8")
    dr_src = (HERE / "dense_reference.py").read_text(encoding="utf-8")
    plan_sha = hashlib.sha256(PLAN.read_bytes()).hexdigest()
    cells = [
        md(f"# SALSARec dense-reference re-evaluation and re-gating: {ds}\n\n"
           f"Protocol `EXPERIMENT_PLAN_dense_reference.md` (SHA-256 `{plan_sha}`). No model is retrained.\n\n"
           "Part A re-scores the saved top-10 list of every published arm with a semantic reference defined for "
           "every item (cosine to the paper's 3-recent-item state). Integrity gate: the re-scored primary arms must "
           "reproduce the archived per-user conflict to 1e-9. Part B re-runs the per-user gate under the dense reference."),
        code("%%writefile gate_variants.py\n" + gv_src),
        code("%%writefile dense_reference.py\n" + dr_src),
        code(f'''import json, os, sys, time, hashlib, shutil
from pathlib import Path
DATASET = {ds!r}
REF = {cfg["reference_variant"]!r}
SEEDS = {SEEDS}
PLAN_SHA256 = {plan_sha!r}
MODULE_SHA = {{"gate_variants.py": {norm_sha(gv_src)!r}, "dense_reference.py": {norm_sha(dr_src)!r}}}
N_DRAWS = 10_000
RESCORE_ALGOS = {{"behavior_cloning", "iql_tabular", "iql_safety_constrained", "iql_prior_ablation"}}
PRIMARY = {{f"{{REF}}/behavior_cloning", f"{{REF}}/iql_tabular", f"{{REF}}/iql_safety_constrained"}}
INPUT, WORK = Path("/kaggle/input"), Path("/kaggle/working")
RESULTS = WORK / "results" / DATASET
(RESULTS / "partA_arms").mkdir(parents=True, exist_ok=True)
(RESULTS / "partB_seeds").mkdir(parents=True, exist_ok=True)
for name, sha in MODULE_SHA.items():
    text = Path(name).read_text(encoding="utf-8").replace("\\r\\n", "\\n").rstrip()
    assert hashlib.sha256(text.encode("utf-8")).hexdigest() == sha, f"module drift: {{name}}"
print("plan", PLAN_SHA256, MODULE_SHA)'''),
        md("## 1. Locate code, data, embeddings and every published arm"),
        code('''REQUIRED = ("eval/conflict_reference.py", "eval/semantic.py", "eval/metrics.py", "data/processed.py",
            "models/ranker_iql/safety_constrained.py")
def walk_dirs(pred, limit=2000):
    hits = []
    for d, _, _ in os.walk(INPUT):
        p = Path(d)
        if pred(p):
            hits.append(p)
            if len(hits) >= limit:
                break
    return hits
units = walk_dirs(lambda p: p.name == REF and p.parent.name.startswith("seed_") and (p / "m4/models/ranker_iql_safe.pkl").is_file())
src = [p for p in walk_dirs(lambda p: p.name == "rga" and p.parent.name == "src") if all((p / m).is_file() for m in REQUIRED)]
src.sort(key=lambda p: (not any(str(u).startswith(str(p.parent.parent) + os.sep) for u in units), "repo" in p.parts, len(p.parts)))
assert src, "Thesis-code src/rga with required modules not found"
sys.path.insert(0, str(src[0].parent)); print("code:", src[0])
proc = [p for p in walk_dirs(lambda p: p.name == DATASET and p.parent.name == "processed" and (p / "splits/test.csv").is_file())]
assert proc, "processed data not found"; PROC = proc[0]
emb = sorted(INPUT.rglob(f"indices/{DATASET}/llm-st-all-MiniLM-L6-v2/embeddings.npy"), key=lambda p: len(str(p)))
assert emb, "embeddings.npy not found"; EMB = emb[0]
out_roots = sorted({p for p in walk_dirs(lambda p: p.name == DATASET and p.parent.name == "outputs")}, key=lambda p: len(str(p)))
by_seed = {int(u.parent.name.split("_")[1]): u for u in units}
assert all(s in by_seed for s in SEEDS), f"missing seeds {[s for s in SEEDS if s not in by_seed]}"
print("processed:", PROC); print("embeddings:", EMB); print("output roots:", out_roots)'''),
        code('''import importlib, pandas as pd, numpy as np
import gate_variants as gv, dense_reference as dr
importlib.reload(gv); importlib.reload(dr)
t0 = time.time()
SEM = dr.load_semantics(PROC, EMB)
CTX = dr.load_context(PROC)
arms = dr.discover_arms(out_roots, DATASET)
arms.to_csv(RESULTS / "partA_arm_inventory.csv", index=False)
print(f"semantics {len(SEM.state3)} users, {len(arms)} arms ({time.time()-t0:.0f}s)")
print(arms.groupby(["kind", "variant", "algo"]).size().to_string())'''),
        md("## 2. Part A: re-score every published arm (checkpointed)"),
        code('''records = []
for i, a in arms.iterrows():
    key = hashlib.sha1(a["path"].encode()).hexdigest()[:12]
    out = RESULTS / "partA_arms" / f"{key}.csv.gz"; meta = RESULTS / "partA_arms" / f"{key}.json"
    if meta.is_file():
        records.append(json.loads(meta.read_text())); continue
    rescore = a["variant"] == REF and a["algo"] in RESCORE_ALGOS
    df, rec = dr.evaluate_arm(a.to_dict(), SEM, CTX, REF, rescore=rescore)
    df.to_csv(out, index=False); meta.write_text(json.dumps(rec, default=float)); records.append(rec)
    if rec["arm"] in PRIMARY and not rec["replay_passed"]:
        raise RuntimeError("Primary-arm replay failed: " + json.dumps(rec, default=float))
    if rec["rescored"] or rec["kind"] == "baseline":
        print(f"{rec['arm']} seed={rec['seed']} replay={rec['replay_passed']} maxdiff={rec['replay_max_abs_diff']} rank_mismatch={rec.get('rank_mismatch_users')}")
pd.DataFrame(records).to_csv(RESULTS / "partA_replay_records.csv", index=False)
anch = []
for s in SEEDS:
    c = dr.find_candidates(by_seed[s], REF)
    anch.append(dr.anchor_rows(gv.read_candidates(c), SEM, CTX, s))
pd.concat(anch).to_csv(RESULTS / "partA_anchor_rows.csv.gz", index=False)
print(f"Part A scoring done ({time.time()-t0:.0f}s)")'''),
        code('''rows = pd.concat([pd.read_csv(p) for p in (RESULTS / "partA_arms").glob("*.csv.gz")] +
                 [pd.read_csv(RESULTS / "partA_anchor_rows.csv.gz")], ignore_index=True)
tab = dr.arm_table(rows); tab.to_csv(RESULTS / "partA_arm_table.csv", index=False)
pa = dr.part_a_contrasts(rows, REF, n_draws=N_DRAWS); pa.to_csv(RESULTS / "partA_prespecified_contrasts.csv", index=False)
ab = dr.ablation_contrasts(rows, REF, n_draws=N_DRAWS); ab.to_csv(RESULTS / "partA_ablation_contrasts.csv", index=False)
show = [c for c in ["arm", "n_seeds", "c_score_mean", "c_rank_mean", "r_tau_mean", "s_abs_mean", "prof_c_rank_mean", "prof_s_abs_mean"] if c in tab.columns]
print(tab[show].round(4).to_string(index=False))
print(pa.round(5).to_string(index=False))
print(ab.round(5).to_string(index=False))'''),
        md("## 3. Part B: re-gate under the dense reference (checkpointed per seed)"),
        code('''log = []
for s in SEEDS:
    meta = RESULTS / "partB_seeds" / f"seed_{s}.json"; out = RESULTS / "partB_seeds" / f"seed_{s}.csv.gz"
    if meta.is_file():
        log.append(json.loads(meta.read_text())); continue
    t1 = time.time()
    res = dr.run_seed_part_b(by_seed[s], PROC, dr.find_candidates(by_seed[s], REF), s, SEM)
    res.pop("rows").to_csv(out, index=False)
    res["seconds"] = time.time() - t1
    meta.write_text(json.dumps(res, default=float)); log.append(res)
    print(f"seed {s}: alpha_max dense={res['selected_alpha_max_dense']} (published {res['published_alpha_max']}) "
          f"G-conf={res['G-conf_alpha']} G-acc={res['G-acc_alpha']} prop2={res['prop2_violations']} ({res['seconds']:.0f}s)")
rb = pd.concat([pd.read_csv(RESULTS / "partB_seeds" / f"seed_{s}.csv.gz") for s in SEEDS], ignore_index=True)
assert rb.loc[rb.arm == "PU", "violation"].fillna(0).sum() == 0, "dense gate violated its constraint"
summ = gv.arm_summary(rb)
sabs = rb.groupby(["arm", "seed"])["s_abs"].mean().groupby("arm").agg(["mean", "std"]).rename(columns=lambda c: f"s_abs_{c}")
summ = summ.merge(sabs, left_on="arm", right_index=True, how="left"); summ.to_csv(RESULTS / "partB_arm_summary.csv", index=False)
pb = gv.analyze(rb, n_draws=N_DRAWS); pb.to_csv(RESULTS / "partB_prespecified_contrasts.csv", index=False)
extra = []
for a, b in (("PU", "BC"), ("PU", "IQL"), ("IQL", "BC")):
    for m in ("ndcg@10", "recall@10", "avg_conflict", "s_abs"):
        diff, _, _ = gv.paired_matrix(rb, a, b, m)
        extra.append({"contrast": f"{a} - {b}", "metric": m, **gv.shared_user_bootstrap(diff, n_draws=N_DRAWS)})
extra = pd.DataFrame(extra); extra["holm_tail"] = gv.holm(extra["tail"].tolist())
extra.to_csv(RESULTS / "partB_policy_contrasts.csv", index=False)
print(summ[summ.arm.isin(["BC", "IQL", "PU", "PU-published-amax", "G-conf", "G-acc"])][["arm", "ndcg@10_mean", "recall@10_mean", "avg_conflict_mean", "s_abs_mean", "violation_mean", "alpha_mean"]].round(5).to_string(index=False))
print(pb.round(5).to_string(index=False)); print(extra.round(5).to_string(index=False))'''),
        code('''import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
s = summ.set_index("arm")
fig, ax = plt.subplots(figsize=(5.2, 3.8))
for prefix, style, label in (("G-grid", "s--", "Global mixing"), ("PU-sweep", "o-", "Per-user gate (dense ref.), alpha_max sweep")):
    keys = sorted([a for a in s.index if a.startswith(prefix + "@")], key=lambda a: float(a.split("@")[1]))
    ax.plot(s.loc[keys, "avg_conflict_mean"], s.loc[keys, "ndcg@10_mean"], style, ms=4, lw=1.2, label=label)
ax.plot(s.loc["PU", "avg_conflict_mean"], s.loc["PU", "ndcg@10_mean"], "*", ms=12, label="Re-gated SALSARec")
ax.axvline(s.loc["BC", "avg_conflict_mean"], color="0.5", ls=":", lw=1)
ax.set_xlabel("Mean list conflict, dense reference"); ax.set_ylabel("NDCG@10"); ax.set_title(DATASET); ax.grid(alpha=.3); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(RESULTS / f"frontier_dense_{DATASET}.pdf"); fig.savefig(RESULTS / f"frontier_dense_{DATASET}.png", dpi=200)
(RESULTS / "run_record.json").write_text(json.dumps({"dataset": DATASET, "plan_sha256": PLAN_SHA256, "module_sha": MODULE_SHA,
    "seeds": SEEDS, "n_draws": N_DRAWS, "partB": [{k: v for k, v in x.items() if k != "selection"} for x in log],
    "partB_selection": {x["seed"]: x["selection"] for x in log}}, indent=1, default=float))
shutil.make_archive(str(WORK / f"dense_reference_{DATASET}_results"), "zip", RESULTS)
print("done", sorted(p.name for p in RESULTS.iterdir()))'''),
    ]
    for c in cells:
        c["id"] = hashlib.sha256(json.dumps(c["source"]).encode()).hexdigest()[:8]
        if c["cell_type"] == "code" and not c["source"].startswith("%%"):
            compile(c["source"], c["id"], "exec")
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out_dir", default="kaggle_dense")
    args = ap.parse_args()
    for ds, cfg in DATASETS.items():
        d = HERE / args.out_dir / ds
        d.mkdir(parents=True, exist_ok=True)
        (d / f"dense_reference_{ds}.ipynb").write_text(json.dumps(notebook(ds), indent=1), encoding="utf-8")
        (d / "kernel-metadata.json").write_text(json.dumps({
            "id": cfg["kernel_id"], "title": f"SALSARec {ds} dense reference v1", "code_file": f"dense_reference_{ds}.ipynb",
            "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False,
            "enable_internet": False, "dataset_sources": cfg["dataset_sources"], "kernel_sources": cfg["kernel_sources"],
            "competition_sources": [], "model_sources": []}, indent=1), encoding="utf-8")
        print(d)


if __name__ == "__main__":
    main()
