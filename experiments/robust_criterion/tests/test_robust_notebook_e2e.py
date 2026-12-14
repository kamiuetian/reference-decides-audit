"""Execute the generated robust-criterion notebooks (KuaiRec text mode, KuaiRand tag mode) on a fake
/kaggle/input tree. The archived Part B summary is replaced by one computed here on the same tree."""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "repo" / "src"), str(ROOT.parents[1] / "src"), str(ROOT), str(HERE), str(HERE / "fake_st")]
from test_dense_reference import build_tree, SEEDS, DS, REF  # noqa: E402
from test_real_text import add_text_inputs  # noqa: E402
import gate_variants as gv  # noqa: E402
import dense_reference as dr  # noqa: E402
import common_score as cs  # noqa: E402


def run(ds):
    nb = json.loads((ROOT / f"kaggle_robust/{ds}/robust_{ds}.ipynb").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        inp = td / "input" / "notebooks" / "owner" / "r3"; inp.mkdir(parents=True)
        tc, proc, idx = build_tree(inp, structured=True, **({} if ds == "kuairec" else {}))
        shutil.copytree(ROOT / "repo/src", tc / "src", ignore=shutil.ignore_patterns("__pycache__"))
        if ds == "kuairec":
            add_text_inputs(tc, 90, np.random.default_rng(1))
        else:  # tag mode needs a tags column
            items = pd.read_csv(proc / "items.csv")
            rng = np.random.default_rng(2)
            items["tags"] = [",".join(str(t) for t in rng.choice(12, size=2, replace=False)) for _ in range(len(items))]
            items.to_csv(proc / "items.csv", index=False)
        sem = dr.load_semantics(proc, idx / "embeddings.npy")
        rows = []
        for s in SEEDS:
            unit = tc / "outputs" / DS / "seed_runs" / f"seed_{s}" / REF
            rows.append(cs.run_seed(unit, proc, unit / "m3/candidates.jsonl", s, sem)["rows"])
        arch_path = td / "archived.csv"
        gv.arm_summary(pd.concat(rows, ignore_index=True)).to_csv(arch_path, index=False)
        work = td / "working"; work.mkdir()
        parts = []
        for cell in nb["cells"]:
            if cell["cell_type"] != "code":
                continue
            s = cell["source"]
            if s.startswith("%%writefile "):
                name, body = s.split("\n", 1); (work / name.split()[1]).write_text(body, encoding="utf-8"); continue
            s = (s.replace('Path("/kaggle/input"), Path("/kaggle/working")', f'Path(r"{td / "input"}"), Path(r"{work}")')
                  .replace("SEEDS = [101, 211, 307, 419, 523, 631, 743, 857, 967, 1087]", f"SEEDS = {SEEDS}")
                  .replace("N_DRAWS = 10_000", "N_DRAWS = 300"))
            if ds == "kuairand":
                s = s.replace("DATASET, REF, MODE = 'kuairand', 'rq23_kuairand_confirmatory_top300_qgen', 'tags'",
                              f"DATASET, REF, MODE = {DS!r}, {REF!r}, 'tags'")
            s = re.sub(r"ARCHIVED = pd\.read_csv\(io\.StringIO\(.*?\)\)\n", lambda m: f'ARCHIVED = pd.read_csv(r"{arch_path}")\n', s, flags=re.S)
            parts.append(s)
        (work / "run.py").write_text("\n\n".join(parts), encoding="utf-8")
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(HERE), str(HERE / "fake_st")]))
        r = subprocess.run([sys.executable, "run.py"], cwd=work, capture_output=True, text=True, env=env, encoding="utf-8")
        print(r.stdout[-3500:])
        if r.returncode:
            print(r.stderr[-5000:]); raise SystemExit(f"ROBUST NOTEBOOK FAILED ({ds})")
        res = work / "results" / DS
        for n in ("rid/replay_check.csv", "rid/primary_contrasts.csv", "rid/arm_summary.csv", "run_record.json"):
            assert (res / n).is_file(), n
        prim = pd.read_csv(res / "rid/primary_contrasts.csv")
        if ds == "kuairec":
            assert len(prim) == 10, len(prim)
            v2 = json.loads((res / "v2_strict.json").read_text()); assert {"minilm_id", "mml12", "bgezh"} <= set(v2)
        else:
            assert len(prim) == 6, len(prim)
            assert len(pd.read_csv(res / "tag/primary_contrasts.csv")) == 7
        assert (work / f"robust_{DS}_results.zip").is_file()
        print(f"ROBUST NOTEBOOK E2E PASSED ({ds})")


if __name__ == "__main__":
    subprocess.run([sys.executable, str(ROOT / "build_robust_notebook.py")], check=True, cwd=ROOT)
    for ds in sys.argv[1:] or ["kuairec", "kuairand"]:
        run(ds)
