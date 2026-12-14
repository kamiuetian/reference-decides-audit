"""Build Kaggle notebooks for the common-score re-analysis (EXPERIMENT_PLAN_common_score.md).

Usage:  python build_common_score_notebook.py --out_dir kaggle_common
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from build_dense_notebook import DATASETS as DENSE, SEEDS, md, code, norm_sha

HERE = Path(__file__).resolve().parent
PLAN = HERE / "EXPERIMENT_PLAN_common_score.md"
ARCHIVE = {"kuairec": HERE / "results_dense_kuairec_v1/full/partB_arm_summary.csv",
           "kuairand": HERE / "results_dense_kuairand_v1/partB_arm_summary.csv"}
KERNEL = {"kuairec": "muhammadkamrancs/salsarec-kuairec-common-score-v1",
          "kuairand": "muhammadjamalahmed/salsarec-kuairand-common-score-v1"}


def notebook(ds: str) -> dict:
    cfg = DENSE[ds]
    srcs = {n: (HERE / n).read_text(encoding="utf-8") for n in ("gate_variants.py", "dense_reference.py", "common_score.py")}
    plan_sha = hashlib.sha256(PLAN.read_bytes()).hexdigest()
    arch = pd.read_csv(ARCHIVE[ds])
    arch = arch[arch.arm.isin(["PU", "G-conf", "G-acc", "BC", "IQL"])][["arm", "avg_conflict_mean", "ndcg@10_mean"]]
    cells = [
        md(f"# SALSARec common-score re-analysis of re-gated policies: {ds}\n\n"
           f"Protocol `EXPERIMENT_PLAN_common_score.md` (SHA-256 `{plan_sha}`). No model is retrained; gate "
           "decisions are those of dense-reference Part B, verified against the archived summary to 1e-9."),
        *[code(f"%%writefile {n}\n" + s) for n, s in srcs.items()],
        code(f'''import json, os, sys, time, hashlib, shutil, io
from pathlib import Path
import pandas as pd, numpy as np
DATASET = {ds!r}
REF = {cfg["reference_variant"]!r}
SEEDS = {SEEDS}
PLAN_SHA256 = {plan_sha!r}
MODULE_SHA = {{{", ".join(f"{n!r}: {norm_sha(s)!r}" for n, s in srcs.items())}}}
ARCHIVED = pd.read_csv(io.StringIO({arch.to_csv(index=False)!r}))
N_DRAWS = 10_000
INPUT, WORK = Path("/kaggle/input"), Path("/kaggle/working")
RESULTS = WORK / "results" / DATASET
(RESULTS / "seeds").mkdir(parents=True, exist_ok=True)
for name, sha in MODULE_SHA.items():
    text = Path(name).read_text(encoding="utf-8").replace("\\r\\n", "\\n").rstrip()
    assert hashlib.sha256(text.encode("utf-8")).hexdigest() == sha, f"module drift: {{name}}"
print("plan", PLAN_SHA256)'''),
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
by_seed = {int(u.parent.name.split("_")[1]): u for u in units}
assert all(s in by_seed for s in SEEDS), f"missing seeds {[s for s in SEEDS if s not in by_seed]}"
import importlib, gate_variants as gv, dense_reference as dr, common_score as cs
importlib.reload(gv); importlib.reload(dr); importlib.reload(cs)
SEM = dr.load_semantics(PROC, EMB); print("processed:", PROC, "embeddings:", EMB)'''),
        code('''log = []
for s in SEEDS:
    meta = RESULTS / "seeds" / f"seed_{s}.json"; out = RESULTS / "seeds" / f"seed_{s}.csv.gz"
    if meta.is_file():
        log.append(json.loads(meta.read_text())); continue
    t1 = time.time()
    res = cs.run_seed(by_seed[s], PROC, dr.find_candidates(by_seed[s], REF), s, SEM)
    res.pop("rows").to_csv(out, index=False); res["seconds"] = time.time() - t1
    meta.write_text(json.dumps(res, default=float)); log.append(res)
    print(f"seed {s}: alpha_max={res['selected_alpha_max_dense']} G-conf={res['G-conf_alpha']} G-acc={res['G-acc_alpha']} ({res['seconds']:.0f}s)")
rows = pd.concat([pd.read_csv(RESULTS / "seeds" / f"seed_{s}.csv.gz") for s in SEEDS], ignore_index=True)
rp = cs.replay_against_archive(rows, ARCHIVED); rp.to_csv(RESULTS / "replay_check.csv", index=False)
print(rp.to_string(index=False))
assert rp["passed"].all(), "integrity check failed: selections differ from archived Part B"
sm = cs.summary(rows); sm.to_csv(RESULTS / "arm_summary.csv", index=False)
prim = cs.contrasts(rows, cs.PRIMARY, n_draws=N_DRAWS); prim.to_csv(RESULTS / "primary_contrasts.csv", index=False)
sec = cs.contrasts(rows, cs.SECONDARY, n_draws=N_DRAWS); sec.to_csv(RESULTS / "secondary_contrasts.csv", index=False)
show = ["arm", "ndcg@10_mean", "avg_conflict_mean", "c_q_mean", "c_b_mean", "r_tau_mean", "viol_c_q_mean", "viol_c_b_mean", "viol_r_tau_mean", "violation_mean"]
print(sm[sm.arm.isin(["BC", "IQL", "PU", "G-conf", "G-acc"])][show].round(4).to_string(index=False))
print(sm[sm.arm.str.startswith("G-grid")][show].round(4).to_string(index=False))
print(prim.round(5).to_string(index=False)); print(sec.round(5).to_string(index=False))
(RESULTS / "run_record.json").write_text(json.dumps({"dataset": DATASET, "plan_sha256": PLAN_SHA256, "module_sha": MODULE_SHA,
    "seeds": SEEDS, "n_draws": N_DRAWS, "log": log}, indent=1, default=float))
shutil.make_archive(str(WORK / f"common_score_{DATASET}_results"), "zip", RESULTS)
print("done")'''),
    ]
    for c in cells:
        c["id"] = hashlib.sha256(json.dumps(c["source"]).encode()).hexdigest()[:8]
        if c["cell_type"] == "code" and not c["source"].startswith("%%"):
            compile(c["source"], c["id"], "exec")
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out_dir", default="kaggle_common")
    args = ap.parse_args()
    for ds, cfg in DENSE.items():
        d = HERE / args.out_dir / ds
        d.mkdir(parents=True, exist_ok=True)
        (d / f"common_score_{ds}.ipynb").write_text(json.dumps(notebook(ds), indent=1), encoding="utf-8")
        (d / "kernel-metadata.json").write_text(json.dumps({
            "id": KERNEL[ds], "title": f"SALSARec {ds} common score v1", "code_file": f"common_score_{ds}.ipynb",
            "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False,
            "enable_internet": False, "dataset_sources": cfg["dataset_sources"], "kernel_sources": cfg["kernel_sources"],
            "competition_sources": [], "model_sources": []}, indent=1), encoding="utf-8")
        print(d)


if __name__ == "__main__":
    main()
