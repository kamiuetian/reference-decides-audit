"""Build the Kaggle notebooks for the gate-variant experiments (one per dataset).

The analysis module gate_variants.py is written into each notebook with %%writefile,
so the only Kaggle inputs are the Thesis-code bundle and the earlier run outputs that
hold the frozen seed units.

Usage:  python build_notebook.py --out_dir kaggle
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLAN = (HERE / "EXPERIMENT_PLAN_gate_variants.md") if (HERE / "EXPERIMENT_PLAN_gate_variants.md").exists() else HERE.parent / "SALSARec_publication_20261207" / "EXPERIMENT_PLAN_gate_variants.md"

DATASETS = {
    "kuairec": {
        "reference_variant": "rq23_kuairec_safeope_safety_iql",
        "candidate_sha256": "36761e078ac2801ccb58d59ab9df996f327e020b27425f0dbfddb632fa6fa5e8",
        # Published ten-seed PU means (paper Table primary_verified_means).
        "published": {"ndcg@10": 0.05614651, "recall@10": 0.00147715, "avg_conflict": 0.272710},
        "kernel_id": "muhammadkamrancs/salsarec-kuairec-gate-variants-v1",
        "kernel_sources": ["muhammadkamrancs/salsarec-kuairec-component-ablations-r3"],
        "dataset_sources": ["muhammadkamrancs/salsarec-seeded-code-r2"],
    },
    "kuairand": {
        "reference_variant": "rq23_kuairand_confirmatory_top300_qgen",
        "candidate_sha256": "21c85dfd3625fb19a3aefc50699e460d2c0974015b80b8d003afc209915afef7",
        "published": {"ndcg@10": 0.01059094, "recall@10": 0.00036437, "avg_conflict": 0.240159},
        # KuaiRand runs live on the second Kaggle account (muhammadjamalahmed).
        "kernel_id": "muhammadjamalahmed/salsarec-kuairand-gate-variants-v1",
        "kernel_sources": ["muhammadjamalahmed/salsarec-kuairand-component-ablations-r2"],
        "dataset_sources": ["muhammadkamrancs/salsarec-seeded-code-r2"],
    },
}
SEEDS = [101, 211, 307, 419, 523, 631, 743, 857, 967, 1087]


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text}


def notebook(dataset: str) -> dict:
    cfg = DATASETS[dataset]
    module_src = (HERE / "gate_variants.py").read_text(encoding="utf-8")
    plan_sha = hashlib.sha256(PLAN.read_bytes()).hexdigest()
    # Hash of normalized text (LF endings, no trailing whitespace) so %%writefile and
    # platform line endings cannot cause a false drift alarm.
    module_sha = hashlib.sha256(module_src.replace("\r\n", "\n").rstrip().encode("utf-8")).hexdigest()
    cells = [
        md(f"# SALSARec gate variants: {dataset}\n\n"
           "Extraction-only experiments E1 (per-user gate vs. global mixing) and E2 (alpha_max sweep). "
           "No model is refitted: every arm reuses each seed's frozen `ranker_iql_safe.pkl`, candidate file "
           "and processed splits.\n\n"
           f"Protocol: `EXPERIMENT_PLAN_gate_variants.md` (SHA-256 `{plan_sha}`). "
           f"Analysis module SHA-256 `{module_sha}`.\n\n"
           "**Order of operations.** (1) locate inputs; (2) a replay check must reproduce the archived per-user "
           "metrics of the published run for every seed before any new arm is reported; (3) run all arms with "
           "per-seed checkpoints; (4) pre-specified statistics; (5) package outputs."),
        code("%%writefile gate_variants.py\n" + module_src),
        code(f'''import json, os, sys, time, zipfile, tarfile, hashlib, shutil
from pathlib import Path
DATASET = {dataset!r}
REFERENCE_VARIANT = {cfg["reference_variant"]!r}
EXPECTED_CANDIDATE_SHA = {cfg["candidate_sha256"]!r}
PUBLISHED = {json.dumps(cfg["published"])}
SEEDS = {SEEDS}
PLAN_SHA256 = {plan_sha!r}
MODULE_SHA256 = {module_sha!r}
N_DRAWS = 10_000
STOP_ON_REPLAY_FAILURE = True
INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
RESTORE = WORK / "restore"
RESULTS = WORK / "results" / DATASET
RESULTS.mkdir(parents=True, exist_ok=True)
_module_text = Path("gate_variants.py").read_text(encoding="utf-8").replace("\\r\\n", "\\n").rstrip()
assert hashlib.sha256(_module_text.encode("utf-8")).hexdigest() == MODULE_SHA256, "module drift"
print("plan", PLAN_SHA256, "module", MODULE_SHA256)'''),
        md("## 1. Locate code and frozen artifacts\n\nCode: any attached folder or archive containing `src/rga`. "
           "Artifacts: seed units `outputs/<dataset>/seed_runs/seed_<s>/<reference>/m4/models/ranker_iql_safe.pkl`, "
           "processed splits `data/processed/<dataset>/splits`, and the reference `m3/candidates.jsonl`. "
           "Archives are searched and only the needed members are extracted."),
        code('''def find_dirs(root, predicate, limit=50):
    hits = []
    for dirpath, dirnames, _ in os.walk(root):
        p = Path(dirpath)
        if predicate(p):
            hits.append(p)
            if len(hits) >= limit:
                break
    return hits

NEEDED = (f"data/processed/{DATASET}/", "/src/rga/", f"/{REFERENCE_VARIANT}/m3/candidates.jsonl",
          f"/{REFERENCE_VARIANT}/m4/models/ranker_iql_safe.pkl",
          f"/{REFERENCE_VARIANT}/m4/bandit/iql_safety_constrained/per_user_metrics.csv",
          f"/{REFERENCE_VARIANT}/m4/models/safety_selection.json")

def wanted(name):
    n = "/" + name.replace("\\\\", "/")
    if "/src/rga/" in n:
        return n.endswith(".py")
    return any(k in n for k in NEEDED)

def extract_needed(archive):
    target = RESTORE / archive.stem
    count = 0
    try:
        if zipfile.is_zipfile(archive):
            with zipfile.ZipFile(archive) as z:
                for m in z.namelist():
                    if wanted(m) and not m.endswith("/"):
                        z.extract(m, target); count += 1
        elif tarfile.is_tarfile(archive):
            with tarfile.open(archive) as t:
                for m in t:
                    if m.isfile() and wanted(m.name):
                        t.extract(m, target); count += 1
    except Exception as exc:
        print("skip", archive, exc)
    return count

def locate():
    roots = [INPUT, RESTORE]
    src = [p for r in roots if r.exists() for p in find_dirs(r, lambda p: p.name == "rga" and p.parent.name == "src" and (p / "eval").is_dir())]
    units = sorted({p.parent.parent for r in roots if r.exists()
                    for p in find_dirs(r, lambda p: p.name == "models" and (p / "ranker_iql_safe.pkl").is_file()
                                       and p.parent.parent.name == REFERENCE_VARIANT and p.parent.parent.parent.name.startswith("seed_"), limit=500)})
    proc = [p for r in roots if r.exists() for p in find_dirs(r, lambda p: p.name == DATASET and p.parent.name == "processed" and (p / "splits" / "test.csv").is_file())]
    return src, units, proc

src_dirs, unit_dirs, proc_dirs = locate()
if not (src_dirs and unit_dirs and proc_dirs):
    RESTORE.mkdir(exist_ok=True)
    archives = [p for p in INPUT.rglob("*") if p.is_file() and p.suffix in {".zip", ".tar", ".gz", ".tgz"}]
    print("searching", len(archives), "archives")
    for a in sorted(archives, key=lambda p: p.stat().st_size):
        n = extract_needed(a)
        if n:
            print(f"extracted {n} members from {a}")
    src_dirs, unit_dirs, proc_dirs = locate()

print("code:", src_dirs[:3]); print("processed:", proc_dirs[:3]); print("seed units:", len(unit_dirs))
REQUIRED_MODULES = ("eval/conflict_reference.py", "eval/semantic.py", "eval/metrics.py",
                    "data/processed.py", "models/ranker_iql/safety_constrained.py")
src_dirs = [p for p in src_dirs if all((p / m).is_file() for m in REQUIRED_MODULES)]
assert src_dirs, "No Thesis-code src/rga with the required modules: attach the code bundle"
assert proc_dirs, f"data/processed/{DATASET} not found"
# Prefer the code copy in the same tree as the frozen seed units (the version that pickled them).
def _shares_root(p):
    root = p.parent.parent  # .../Thesis-code
    return any(str(u).startswith(str(root) + os.sep) for u in unit_dirs)
src_dirs.sort(key=lambda p: (not _shares_root(p), "repo" in p.parts, len(p.parts)))
print("using code:", src_dirs[0])
sys.path.insert(0, str(src_dirs[0].parent))
PROC = proc_dirs[0]
by_seed = {}
for u in unit_dirs:
    s = int(u.parent.name.split("_")[1])
    by_seed.setdefault(s, u)
missing = [s for s in SEEDS if s not in by_seed]
assert not missing, f"missing seed units: {missing}"

def candidates_for(unit):
    own = unit / "m3/candidates.jsonl"
    if own.is_file():
        return own
    shared = unit.parent.parent.parent / REFERENCE_VARIANT / "m3/candidates.jsonl"
    if shared.is_file():
        return shared
    hits = [p for r in (INPUT, RESTORE) if r.exists() for p in r.rglob(f"{REFERENCE_VARIANT}/m3/candidates.jsonl")]
    assert hits, f"no candidates.jsonl for {unit}"
    return hits[0]
CANDS = {s: candidates_for(by_seed[s]) for s in SEEDS}
print(json.dumps({s: str(by_seed[s]) for s in SEEDS}, indent=1))'''),
        md("## 2. Replay check, then all arms (checkpointed per seed)\n\nFor every seed the recomputed per-user "
           "gate (arm `PU`) must match the archived per-user NDCG@10, Recall@10, conflict and gate weight within "
           "1e-9. If any seed fails, the run stops before statistics."),
        code('''import importlib, pandas as pd, numpy as np
import gate_variants as gv
importlib.reload(gv)
log = []
for s in SEEDS:
    out = RESULTS / f"seed_{s}"
    if (out / "summary.json").is_file():
        log.append(json.loads((out / "summary.json").read_text())); print("seed", s, "cached"); continue
    t0 = time.time()
    res = gv.run_seed(by_seed[s], PROC, CANDS[s], s, expected_candidate_sha=EXPECTED_CANDIDATE_SHA)
    out.mkdir(parents=True, exist_ok=True)
    res["test_rows"].to_csv(out / "test_rows.csv.gz", index=False)
    summary = {k: v for k, v in res.items() if k != "test_rows"}
    summary["seconds"] = time.time() - t0
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    log.append(summary)
    rp = res["replay"]
    print(f"seed {s}: replay passed={rp['passed']} ndcg diff={rp.get('ndcg@10_max_abs_diff')} "
          f"conflict diff={rp.get('avg_conflict_max_abs_diff')} alpha diff={rp.get('alpha_max_abs_diff')} "
          f"G-conf={res['validation']['G-conf_alpha']} G-acc={res['validation']['G-acc_alpha']} "
          f"prop2={res['prop2_monotonicity_violations']} ({summary['seconds']:.0f}s)")
    if STOP_ON_REPLAY_FAILURE and not rp["passed"]:
        raise RuntimeError(f"Replay check failed for seed {s}: {json.dumps(rp, default=float)}")
print("candidate file SHA matches the paper's content SHA:", {x["seed"]: x["candidate_sha_matches_expected"] for x in log})'''),
        md("## 3. Pre-specified statistics and descriptive frontier"),
        code('''rows = pd.concat([pd.read_csv(RESULTS / f"seed_{s}" / "test_rows.csv.gz") for s in SEEDS], ignore_index=True)
summary = gv.arm_summary(rows)
pu = summary.set_index("arm").loc["PU"]
reproduced = {m: (float(pu[f"{m}_mean"]), PUBLISHED[m]) for m in PUBLISHED}
print("PU ten-seed means vs published:", reproduced)
for m, (new, old) in reproduced.items():
    assert abs(new - old) < 5e-7 * max(1.0, abs(old)) * 10, f"{m} does not reproduce the paper: {new} vs {old}"
stats = gv.analyze(rows, n_draws=N_DRAWS)
stats.to_csv(RESULTS / "prespecified_contrasts.csv", index=False)
summary.to_csv(RESULTS / "arm_summary.csv", index=False)
prop2 = {x["seed"]: x["prop2_monotonicity_violations"] for x in log}
(RESULTS / "run_record.json").write_text(json.dumps({
    "dataset": DATASET, "plan_sha256": PLAN_SHA256, "module_sha256": MODULE_SHA256, "seeds": SEEDS,
    "n_draws": N_DRAWS, "bootstrap_seed": 20261207, "prop2_violations": prop2,
    "selected": {x["seed"]: {"alpha_max": x["selected_alpha_max"], "G-conf": x["validation"]["G-conf_alpha"],
                             "G-acc": x["validation"]["G-acc_alpha"]} for x in log},
    "replay": {x["seed"]: x["replay"] for x in log}}, indent=1, default=float))
print(stats.to_string(index=False))
show = summary[summary.arm.isin(["PU", "G-conf", "G-acc", "G-grid@0.00", "G-grid@1.00"])]
print(show[["arm", "ndcg@10_mean", "recall@10_mean", "avg_conflict_mean", "violation_mean", "alpha_mean"]].to_string(index=False))'''),
        code('''import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
s = summary.set_index("arm")
def curve(prefix):
    keys = sorted([a for a in s.index if a.startswith(prefix + "@")], key=lambda a: float(a.split("@")[1]))
    return s.loc[keys, "avg_conflict_mean"].to_numpy(), s.loc[keys, "ndcg@10_mean"].to_numpy(), keys
fig, ax = plt.subplots(figsize=(5.2, 3.8))
for prefix, style, label in (("G-grid", "s--", "Global mixing (one alpha for all users)"),
                             ("PU-sweep", "o-", "Per-user gate, alpha_max sweep"),
                             ("PU-fine", "^:", "Per-user gate, fine grid")):
    x, y, _ = curve(prefix)
    ax.plot(x, y, style, ms=4, lw=1.2, label=label)
bc = s.loc["G-grid@0.00"]; iql = s.loc["G-grid@1.00"]
ax.axvline(bc["avg_conflict_mean"], color="0.5", ls=":", lw=1)
ax.annotate("BC", (bc["avg_conflict_mean"], bc["ndcg@10_mean"]))
ax.annotate("IQL", (iql["avg_conflict_mean"], iql["ndcg@10_mean"]))
ax.plot(s.loc["PU", "avg_conflict_mean"], s.loc["PU", "ndcg@10_mean"], "*", ms=12, label="SALSARec (selected)")
ax.set_xlabel("Mean list conflict (lower is better)"); ax.set_ylabel("NDCG@10")
ax.set_title(DATASET); ax.grid(alpha=0.3); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(RESULTS / f"frontier_{DATASET}.pdf"); fig.savefig(RESULTS / f"frontier_{DATASET}.png", dpi=200)'''),
        md("## 4. Package outputs"),
        code('''shutil.make_archive(str(WORK / f"gate_variants_{DATASET}_results"), "zip", RESULTS)
print(sorted(p.name for p in RESULTS.iterdir()))
if RESTORE.exists():
    shutil.rmtree(RESTORE)  # keep the output small; restored inputs are reproducible'''),
    ]
    for c in cells:
        c["id"] = hashlib.sha256(json.dumps(c["source"]).encode()).hexdigest()[:8]
        if c["cell_type"] == "code" and not c["source"].startswith("%%"):
            compile(c["source"], c["id"], "exec")
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


def kernel_metadata(dataset: str) -> dict:
    cfg = DATASETS[dataset]
    return {"id": cfg["kernel_id"], "title": f"SALSARec {dataset} gate variants v1",
            "code_file": f"gate_variants_{dataset}.ipynb", "language": "python", "kernel_type": "notebook",
            "is_private": True, "enable_gpu": False, "enable_tpu": False, "enable_internet": False,
            "dataset_sources": cfg["dataset_sources"], "kernel_sources": cfg["kernel_sources"],
            "competition_sources": [], "model_sources": []}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out_dir", default="kaggle")
    args = ap.parse_args()
    for ds in DATASETS:
        d = HERE / args.out_dir / ds
        d.mkdir(parents=True, exist_ok=True)
        (d / f"gate_variants_{ds}.ipynb").write_text(json.dumps(notebook(ds), indent=1), encoding="utf-8")
        (d / "kernel-metadata.json").write_text(json.dumps(kernel_metadata(ds), indent=1), encoding="utf-8")
        print(d)


if __name__ == "__main__":
    main()
