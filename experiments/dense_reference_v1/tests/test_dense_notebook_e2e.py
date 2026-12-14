"""Execute the generated KuaiRec dense-reference notebook against a fake /kaggle/input tree."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "repo" / "src"), str(ROOT.parents[1] / "src"), str(ROOT), str(HERE)]
from test_dense_reference import build_tree, SEEDS  # noqa: E402


def main():
    subprocess.run([sys.executable, str(ROOT / "build_dense_notebook.py"), "--out_dir", "kaggle_dense"], check=True, cwd=ROOT)
    nb = json.loads((ROOT / "kaggle_dense/kuairec/dense_reference_kuairec.ipynb").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        inp = td / "input" / "notebooks" / "owner" / "r3"
        inp.mkdir(parents=True)
        tc, _, _ = build_tree(inp)
        shutil.copytree(ROOT / "repo/src", tc / "src", ignore=shutil.ignore_patterns("__pycache__"))
        work = td / "working"
        work.mkdir()
        parts = []
        for cell in nb["cells"]:
            if cell["cell_type"] != "code":
                continue
            src = cell["source"]
            if src.startswith("%%writefile "):
                name, body = src.split("\n", 1)
                (work / name.split()[1]).write_text(body, encoding="utf-8")
                continue
            src = (src.replace('Path("/kaggle/input"), Path("/kaggle/working")', f'Path(r"{td / "input"}"), Path(r"{work}")')
                      .replace("SEEDS = [101, 211, 307, 419, 523, 631, 743, 857, 967, 1087]", f"SEEDS = {SEEDS}")
                      .replace("N_DRAWS = 10_000", "N_DRAWS = 300"))
            parts.append(src)
        (work / "run.py").write_text("\n\n".join(parts), encoding="utf-8")
        env = dict(os.environ, PYTHONPATH=str(HERE))
        r = subprocess.run([sys.executable, "run.py"], cwd=work, capture_output=True, text=True, env=env)
        print(r.stdout[-4000:])
        if r.returncode:
            print(r.stderr[-4000:])
            raise SystemExit("DENSE NOTEBOOK FAILED")
        res = work / "results/kuairec"
        for n in ("partA_arm_table.csv", "partA_prespecified_contrasts.csv", "partA_ablation_contrasts.csv",
                  "partA_replay_records.csv", "partB_arm_summary.csv", "partB_prespecified_contrasts.csv",
                  "partB_policy_contrasts.csv", "frontier_dense_kuairec.pdf", "run_record.json"):
            assert (res / n).is_file(), n
        assert (work / "dense_reference_kuairec_results.zip").is_file()
        print("DENSE NOTEBOOK E2E PASSED")


if __name__ == "__main__":
    main()
