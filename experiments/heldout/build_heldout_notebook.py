"""Build the KuaiRec held-out outcome notebook (EXPERIMENT_PLAN_heldout.md, part K).
Usage: python build_heldout_notebook.py --out_dir kaggle_heldout
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import build_text_notebook as bt
import build_pop_matched_notebook as bp

HERE = Path(__file__).resolve().parent
PLAN = HERE / "EXPERIMENT_PLAN_heldout.md"
KERNEL = "muhammadkamrancs/salsarec-kuairec-heldout-v1"
MODULES = ("common_score.py", "heldout.py")

RUN = '''import common_score as cs, heldout as ho
importlib.reload(cs); importlib.reload(ho)
SMALL = sorted(INPUT.rglob("small_matrix.csv")); assert SMALL, "small_matrix.csv not found"
assert BIG, "big_matrix.csv not found"
sp = rt.strict_test_positives(PROC, BIG[0])
STRICT = sp[2.0]
LABELS = ho.small_matrix_labels(PROC, SMALL[0])
SEMS = {t: dr.load_semantics(PROC, EMBS[t]) for t in ("bgezh", "mml12")}
REC = {"plan_sha256": HO_PLAN_SHA256, "module_sha": HO_MODULE_SHA, "strict_match_rate": sp["match_rate"],
       "strict_join": sp["join"], "n_strict_users": len(STRICT), "n_small_users": len(LABELS), "seeds": SEEDS, "runs": {}}
print({k: v for k, v in REC.items() if k not in ("module_sha", "runs")}, flush=True)
out = RESULTS / "heldout"; out.mkdir(parents=True, exist_ok=True)
for s in SEEDS:
    p = out / f"seed_{s}.csv.gz"
    if p.is_file():
        continue
    t1 = time.time()
    g = ho.run_seed(by_seed[s], PROC, dr.find_candidates(by_seed[s], REF), s, STRICT, LABELS, SEMS)
    g.to_csv(p, index=False)
    REC["runs"][s] = {"rows": len(g), "users": int(g.user_id.nunique()), "seconds": time.time() - t1}
    print(s, REC["runs"][s], flush=True)
(RESULTS / "heldout_record.json").write_text(json.dumps(REC, indent=1, default=float))
for f in RESULTS.glob("emb_*.npy"):
    f.unlink()
shutil.make_archive(str(WORK / "heldout_kuairec_results"), "zip", RESULTS)
print("done", f"{time.time()-T0:.0f}s")'''


def notebook() -> dict:
    base = bt.notebook("kuairec")["cells"]
    cut = next(k for k, c in enumerate(base) if c["cell_type"] == "markdown" and c["source"].startswith("## 2."))
    srcs = {n: (HERE / n).read_text(encoding="utf-8") for n in MODULES}
    plan_sha = hashlib.sha256(PLAN.read_bytes()).hexdigest()
    head = bt.md(f"# SALSARec held-out outcomes: kuairec\n\nProtocol `EXPERIMENT_PLAN_heldout.md` (SHA-256 `{plan_sha}`). "
                 "Frozen models; outcome grids per (seed, user, alpha).")
    setup = (f"HO_PLAN_SHA256 = {plan_sha!r}\nHO_MODULE_SHA = {json.dumps({n: bt.norm_sha(s) for n, s in srcs.items()})}\n"
             "for name, sha in HO_MODULE_SHA.items():\n"
             "    t = Path(name).read_text(encoding='utf-8').replace('\\r\\n', '\\n').rstrip()\n"
             "    assert hashlib.sha256(t.encode('utf-8')).hexdigest() == sha, f'module drift: {name}'")
    cells = [head] + base[1:cut] + [bt.code(f"%%writefile {n}\n" + s) for n, s in srcs.items()] + [
        bt.code(setup), bt.md("## 2. References"), bt.code(bp.EMBED), bt.md("## 3. Outcome grids"), bt.code(RUN)]
    for c in cells:
        c["id"] = hashlib.sha256(json.dumps(c["source"]).encode()).hexdigest()[:8]
        if c["cell_type"] == "code" and not c["source"].startswith("%%"):
            compile(c["source"], c["id"], "exec")
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out_dir", default="kaggle_heldout"); a = ap.parse_args()
    c = bt.CFG["kuairec"]
    d = HERE / a.out_dir / "kuairec"; d.mkdir(parents=True, exist_ok=True)
    (d / "heldout_kuairec.ipynb").write_text(json.dumps(notebook(), indent=1), encoding="utf-8")
    (d / "kernel-metadata.json").write_text(json.dumps({
        "id": KERNEL, "title": "SALSARec kuairec heldout v1", "code_file": "heldout_kuairec.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False,
        "enable_internet": c["internet"], "dataset_sources": c["dataset_sources"], "kernel_sources": c["kernel_sources"],
        "competition_sources": [], "model_sources": []}, indent=1), encoding="utf-8")
    print(d)


if __name__ == "__main__":
    main()
