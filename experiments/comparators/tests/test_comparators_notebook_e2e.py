"""Execute the generated KuaiRec comparators notebook against a fake /kaggle/input tree.

The archived Part B summary embedded in the notebook is replaced by one computed here with
dense_reference.run_seed_part_b on the same synthetic tree, so the integrity check is exercised.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "repo" / "src"), str(ROOT.parents[1] / "src"), str(ROOT), str(HERE)]
from test_dense_reference import build_tree, SEEDS, DS, REF  # noqa: E402
import gate_variants as gv  # noqa: E402
import dense_reference as dr  # noqa: E402
import comparators as cp  # noqa: E402
from rga.data.processed import load_processed, seen_items_from_train  # noqa: E402


def main():
    subprocess.run([sys.executable, str(ROOT / "build_comparators_notebook.py")], check=True, cwd=ROOT)
    nb = json.loads((ROOT / "kaggle_comparators/kuairec/comparators_kuairec.ipynb").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        inp = td / "input" / "notebooks" / "owner" / "r3"
        inp.mkdir(parents=True)
        tc, proc, idx = build_tree(inp, structured=True)
        shutil.copytree(ROOT / "repo/src", tc / "src", ignore=shutil.ignore_patterns("__pycache__"))
        sem = dr.load_semantics(proc, idx / "embeddings.npy")
        rows = []
        for s in SEEDS:
            unit = tc / "outputs" / DS / "seed_runs" / f"seed_{s}" / REF
            rows.append(dr.run_seed_part_b(unit, proc, unit / "m3/candidates.jsonl", s, sem)["rows"])
            # archived UCB lists from a known parameter set
            _, _, _, train, _, _ = load_processed(proc)
            seen = seen_items_from_train(train)
            ucb = cp.make_ucb(cp.ucb_stats(proc, "binary"), 1.0, 0.05)
            cands = gv.read_candidates(unit / "m3/candidates.jsonl")
            lists = cp.ucb_lists(ucb, cands, seen, sorted(cands))
            d = unit / "m4/bandit/ucb"; d.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"user_id": list(lists), "top_items": [json.dumps(v) for v in lists.values()]}).to_csv(d / "per_user_metrics.csv", index=False)
        arch_path = td / "archived.csv"
        gv.arm_summary(pd.concat(rows, ignore_index=True)).to_csv(arch_path, index=False)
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
            src = re.sub(r"ARCHIVED = pd\.read_csv\(io\.StringIO\(.*?\)\)\n", lambda m: f'ARCHIVED = pd.read_csv(r"{arch_path}")\n', src, flags=re.S)
            parts.append(src)
        (work / "run.py").write_text("\n\n".join(parts), encoding="utf-8")
        env = dict(os.environ, PYTHONPATH=str(HERE))
        r = subprocess.run([sys.executable, "run.py"], cwd=work, capture_output=True, text=True, env=env)
        print(r.stdout[-3000:])
        if r.returncode:
            print(r.stderr[-4000:])
            raise SystemExit("COMPARATORS NOTEBOOK FAILED")
        res = work / "results/kuairec"
        for n in ("replay_check.csv", "arm_summary.csv", "primary_contrasts.csv", "secondary_contrasts.csv", "run_record.json", "ucb_param_search.csv", "ucb_replay.csv"):
            assert (res / n).is_file(), n
        assert (work / "comparators_kuairec_results.zip").is_file()
        rec = json.loads((res / "run_record.json").read_text())
        assert rec["ucb_family_reportable"] is True, rec["ucb_params"]
        assert len(pd.read_csv(res / "primary_contrasts.csv")) == 12
        print("UCB params", rec["ucb_params"])
        print("COMPARATORS NOTEBOOK E2E PASSED")


if __name__ == "__main__":
    main()
