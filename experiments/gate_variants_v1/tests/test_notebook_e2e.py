"""Execute the generated KuaiRec notebook against a fake /kaggle layout built from synthetic data.

The frozen artifacts are packed into a zip, as Kaggle kernel outputs are, so archive
discovery and selective extraction are exercised. Only paths, the seed list and the
published means (synthetic here) are substituted.
"""
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "repo" / "src"), str(ROOT), str(HERE)]
import pandas as pd  # noqa: E402
from test_gate_variants import make_world, archive_with_real_class  # noqa: E402

REF = "rq23_kuairec_safeope_safety_iql"
SEEDS = [101, 211]


def main():
    subprocess.run([sys.executable, str(ROOT / "build_notebook.py"), "--out_dir", "kaggle"], check=True, cwd=ROOT)
    nb = json.loads((ROOT / "kaggle/kuairec/gate_variants_kuairec.ipynb").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        stage = td / "stage" / "Thesis-code"
        shutil.copytree(ROOT / "repo/src", stage / "src", ignore=shutil.ignore_patterns("__pycache__"))
        # Decoy seen on Kaggle: an older nested copy without eval/conflict_reference.py.
        decoy = stage / "repo/src/rga/eval"
        decoy.mkdir(parents=True)
        (decoy / "__init__.py").write_text("")
        (decoy.parent / "__init__.py").write_text("")
        published = {}
        for s in SEEDS:
            w = td / f"w{s}"
            w.mkdir()
            # Real seeds share one processed dataset and candidate file; only the fitted models differ.
            proc, cand, unit, model = make_world(w, s, alpha_max=1.0, data_seed=7)
            archive_with_real_class(proc, cand, unit, model)
            dest = stage / "outputs/kuairec/seed_runs" / f"seed_{s}" / REF
            shutil.copytree(unit / "m4", dest / "m4")
            (dest / "m3").mkdir(parents=True)
            shutil.copy(cand, dest / "m3/candidates.jsonl")
            if s == SEEDS[0]:
                shutil.copytree(proc, stage / "data/processed/kuairec")
            pm = pd.read_csv(unit / "m4/bandit/iql_safety_constrained/per_user_metrics.csv")
            for k in ("ndcg@10", "recall@10", "avg_conflict"):
                published.setdefault(k, []).append(pm[k].mean())
        # All seeds share one processed dir in this harness, so give every world the same split.
        published = {k: sum(v) / len(v) for k, v in published.items()}
        inp = td / "input" / "outputs-kernel"
        inp.mkdir(parents=True)
        with zipfile.ZipFile(inp / "full_archive.zip", "w") as z:
            for p in stage.rglob("*"):
                if p.is_file():
                    z.write(p, p.relative_to(stage.parent))
        work = td / "working"
        work.mkdir()
        source = []
        for cell in nb["cells"]:
            if cell["cell_type"] != "code":
                continue
            src = cell["source"]
            if src.startswith("%%writefile gate_variants.py\n"):
                (work / "gate_variants.py").write_text(src.split("\n", 1)[1], encoding="utf-8")
                continue
            src = (src.replace('Path("/kaggle/input")', f'Path(r"{td / "input"}")')
                      .replace('Path("/kaggle/working")', f'Path(r"{work}")')
                      .replace("SEEDS = [101, 211, 307, 419, 523, 631, 743, 857, 967, 1087]", f"SEEDS = {SEEDS}")
                      .replace("N_DRAWS = 10_000", "N_DRAWS = 300"))
            if src.startswith("import json, os"):
                src = src.replace("PUBLISHED = {", f"PUBLISHED = {json.dumps(published)}  # synthetic\n_unused = {{", 1)
            source.append(src)
        script = work / "run.py"
        script.write_text("\n\n".join(source), encoding="utf-8")
        import os
        env = dict(os.environ, PYTHONPATH=str(HERE))  # lets the pickled mock models load
        r = subprocess.run([sys.executable, str(script)], cwd=work, capture_output=True, text=True, env=env)
        print(r.stdout[-3000:])
        if r.returncode:
            print(r.stderr[-4000:])
            raise SystemExit("NOTEBOOK FAILED")
        res = work / "results/kuairec"
        for name in ("prespecified_contrasts.csv", "arm_summary.csv", "run_record.json", "frontier_kuairec.pdf"):
            assert (res / name).is_file(), name
        assert (work / "gate_variants_kuairec_results.zip").is_file()
        print("NOTEBOOK E2E PASSED")


if __name__ == "__main__":
    main()
