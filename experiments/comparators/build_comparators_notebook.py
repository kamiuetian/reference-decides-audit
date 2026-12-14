"""Build Kaggle notebooks for the comparator study (EXPERIMENT_PLAN_baselines.md).

Usage:  python build_comparators_notebook.py --out_dir kaggle_comparators
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from build_dense_notebook import DATASETS as DENSE, SEEDS, md, code, norm_sha

HERE = Path(__file__).resolve().parent
PLAN = HERE / "EXPERIMENT_PLAN_baselines.md"
ARCHIVE = {"kuairec": HERE / "results_dense_kuairec_v1/full/partB_arm_summary.csv",
           "kuairand": HERE / "results_dense_kuairand_v1/partB_arm_summary.csv"}
KERNEL = {"kuairec": "muhammadkamrancs/salsarec-kuairec-comparators-v1",
          "kuairand": "muhammadjamalahmed/salsarec-kuairand-comparators-v1"}


def notebook(ds: str) -> dict:
    cfg = DENSE[ds]
    srcs = {n: (HERE / n).read_text(encoding="utf-8") for n in ("gate_variants.py", "dense_reference.py", "common_score.py", "comparators.py")}
    plan_sha = hashlib.sha256(PLAN.read_bytes()).hexdigest()
    arch = pd.read_csv(ARCHIVE[ds])
    arch = arch[arch.arm.isin(["PU", "G-conf", "G-acc", "BC", "IQL"])][["arm", "avg_conflict_mean", "ndcg@10_mean"]]
    cells = [
        md(f"# SALSARec comparators for the per-user gate: {ds}\n\n"
           f"Protocol `EXPERIMENT_PLAN_baselines.md` (SHA-256 `{plan_sha}`). Frozen models; Part B selections are "
           "verified against the archived summary to 1e-9; UCB is refit and must replay its archived lists exactly."),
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
import importlib, gate_variants as gv, dense_reference as dr, common_score as cs, comparators as cp
importlib.reload(gv); importlib.reload(dr); importlib.reload(cs); importlib.reload(cp)
SEM = dr.load_semantics(PROC, EMB); print("processed:", PROC, "embeddings:", EMB)'''),
        code('''from rga.data.processed import load_processed, seen_items_from_train
def ucb_path(s):
    hits = sorted(INPUT.rglob(f"seed_{s}/{REF}/m4/bandit/ucb/per_user_metrics.csv"), key=lambda p: len(str(p)))
    return hits[0] if hits else None
s0 = SEEDS[0]
roots = [by_seed[s0], src[0].parent.parent / "config", src[0].parent.parent / "configs"]
found_lp = cp.config_values([by_seed[s0]], "lambda_pop") + cp.config_values(roots[1:], "lambda_pop")
found_a = cp.config_values(roots, "ucb_alpha")
found_lp = list(dict.fromkeys(found_lp))[:40]; found_a = list(dict.fromkeys(found_a))[:5]
print("config lambda_pop:", found_lp, "ucb_alpha:", found_a)
_, _, _, TRAIN, _, _ = load_processed(PROC); SEEN = seen_items_from_train(TRAIN)
t0 = time.time()
UCB_PARAMS, tried, CACHE = cp.select_ucb(PROC, gv.read_candidates(dr.find_candidates(by_seed[s0], REF)),
                                        cp.archived_lists(ucb_path(s0)), found_lp, found_a)
pd.DataFrame(tried).to_csv(RESULTS / "ucb_param_search.csv", index=False)
print("UCB params:", UCB_PARAMS, f"after {len(tried)} tries, {time.time()-t0:.0f}s")
UCB_OK = UCB_PARAMS is not None
replay = []
if UCB_OK:
    UCB = cp.make_ucb(CACHE[UCB_PARAMS["reward_mode"]], UCB_PARAMS["ucb_alpha"], UCB_PARAMS["lambda_pop"])
    for s in SEEDS:
        p = ucb_path(s)
        mm = cp.replay_mismatch(UCB, gv.read_candidates(dr.find_candidates(by_seed[s], REF)), SEEN, cp.archived_lists(p)) if p else None
        replay.append({"seed": s, "path": str(p), "mismatch_users": mm}); print(replay[-1])
    UCB_OK = all(r["mismatch_users"] == 0 for r in replay)
else:
    c0 = cp.ucb_candidates(found_lp, found_a)[0]
    st = CACHE.get(c0["reward_mode"])
    UCB = cp.make_ucb(st if isinstance(st, dict) else cp.ucb_stats(PROC, "binary"), c0["ucb_alpha"], c0["lambda_pop"])
pd.DataFrame(replay).to_csv(RESULTS / "ucb_replay.csv", index=False)
print("UCB family reportable:", UCB_OK)'''),
        code('''log = []
for s in SEEDS:
    meta = RESULTS / "seeds" / f"seed_{s}.json"; out = RESULTS / "seeds" / f"seed_{s}.csv.gz"
    if meta.is_file():
        log.append(json.loads(meta.read_text())); continue
    t1 = time.time()
    res = cp.run_seed(by_seed[s], PROC, dr.find_candidates(by_seed[s], REF), s, SEM, UCB)
    res.pop("rows").to_csv(out, index=False); res["seconds"] = time.time() - t1
    meta.write_text(json.dumps(res, default=float)); log.append(res)
    print(f"seed {s}: amax={res['selected_alpha_max_dense']} G-conf={res['G-conf_alpha']} G-acc={res['G-acc_alpha']} "
          f"Cal-acc={res['Cal-acc_lambda']} Cal-conf={res['Cal-conf_lambda']} amax_ucb={res['alpha_max_ucb']} "
          f"G-conf-UCB={res['G-conf-UCB_alpha']} G-acc-UCB={res['G-acc-UCB_alpha']} ({res['seconds']:.0f}s)", flush=True)
rows = pd.concat([pd.read_csv(RESULTS / "seeds" / f"seed_{s}.csv.gz") for s in SEEDS], ignore_index=True)
rp = cs.replay_against_archive(rows, ARCHIVED); rp.to_csv(RESULTS / "replay_check.csv", index=False)
print(rp.to_string(index=False))
assert rp["passed"].all(), "integrity check failed: selections differ from archived Part B"
sm = cp.summary(rows); sm.to_csv(RESULTS / "arm_summary.csv", index=False)
prim = cp.contrasts(rows, cp.PRIMARY, n_draws=N_DRAWS); prim["ucb_family_reportable"] = UCB_OK
prim.to_csv(RESULTS / "primary_contrasts.csv", index=False)
sec = cp.contrasts(rows, cp.SECONDARY, n_draws=N_DRAWS); sec.to_csv(RESULTS / "secondary_contrasts.csv", index=False)
show = ["arm", "ndcg@10_mean", "avg_conflict_mean", "c_q_mean", "c_b_mean", "r_tau_mean", "viol_c_q_mean", "viol_c_b_mean", "viol_r_tau_mean", "violation_mean", "alpha_mean"]
main_arms = ["BC", "IQL", "PU", "PU-bin", "G-conf", "G-acc", "Cal-acc", "Cal-conf", "UCB", "PU-UCB", "G-conf-UCB", "G-acc-UCB", "BC-via-UCB-grid"]
print(sm[sm.arm.isin(main_arms)].set_index("arm").loc[[a for a in main_arms if a in set(sm.arm)]].reset_index()[show].round(4).to_string(index=False))
for pre in ("Cal-grid", "UCB-grid"):
    print(sm[sm.arm.str.startswith(pre)][show].round(4).to_string(index=False))
print(prim.round(5).to_string(index=False)); print(sec.round(5).to_string(index=False))
(RESULTS / "run_record.json").write_text(json.dumps({"dataset": DATASET, "plan_sha256": PLAN_SHA256, "module_sha": MODULE_SHA,
    "seeds": SEEDS, "n_draws": N_DRAWS, "ucb_params": UCB_PARAMS, "ucb_family_reportable": UCB_OK, "log": log}, indent=1, default=float))
shutil.make_archive(str(WORK / f"comparators_{DATASET}_results"), "zip", RESULTS)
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
    ap.add_argument("--out_dir", default="kaggle_comparators")
    args = ap.parse_args()
    for ds, cfg in DENSE.items():
        d = HERE / args.out_dir / ds
        d.mkdir(parents=True, exist_ok=True)
        (d / f"comparators_{ds}.ipynb").write_text(json.dumps(notebook(ds), indent=1), encoding="utf-8")
        (d / "kernel-metadata.json").write_text(json.dumps({
            "id": KERNEL[ds], "title": f"SALSARec {ds} comparators v1", "code_file": f"comparators_{ds}.ipynb",
            "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False,
            "enable_internet": False, "dataset_sources": cfg["dataset_sources"], "kernel_sources": cfg["kernel_sources"],
            "competition_sources": [], "model_sources": []}, indent=1), encoding="utf-8")
        print(d)


if __name__ == "__main__":
    main()
