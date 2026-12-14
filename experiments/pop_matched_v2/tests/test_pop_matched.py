"""Tests for pop_matched.py and the generated KuaiRec popularity-matched notebook.

Unit test: a synthetic world where popular items are semantically generic (far from every
user's state) and positives are popularity-skewed. The random-negative AUC is then depressed
below 0.5 while the popularity-matched AUC recovers the true within-bin semantic signal.

Run: python tests/test_pop_matched.py   (from gate_variants_20261207/)
"""
import json
import os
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

from test_dense_reference import build_tree  # noqa: E402
from test_real_text import add_text_inputs  # noqa: E402
import dense_reference as dr  # noqa: E402
import pop_matched as pm  # noqa: E402


def unit():
    rng = np.random.default_rng(0)
    n_items, d, n_users = 2000, 16, 300
    counts = {i: int(1000 / (1 + i)) for i in range(n_items)}  # item 0 most popular
    order = pm.pop_rank(counts, range(n_items))
    assert order[0] == 0 and sorted(order.tolist()) == list(range(n_items))
    generic = rng.normal(size=d); generic /= np.linalg.norm(generic)
    emb = rng.normal(size=(n_items, d))
    w = np.clip(1.0 - np.arange(n_items) / 200, 0, 1)[:, None]  # popular items ~ generic direction
    emb = w * generic + (1 - w) * emb
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    state3, seen, rows = {}, {}, []
    for u in range(n_users):
        s = rng.normal(size=d); s -= (s @ generic) * generic; s /= np.linalg.norm(s)
        state3[u] = s.astype(np.float32); seen[u] = set()
        sims = emb @ s
        pop_pos = list(rng.choice(60, size=6, replace=False))                      # popular, generic
        tail = np.arange(300, n_items); tail_pos = list(tail[np.argsort(-sims[tail])[:3]])  # semantically close
        for t, i in enumerate(pop_pos + tail_pos):
            rows.append({"user_id": u, "item_id": int(i), "timestamp": t})
    sem = dr.Semantics(emb=emb.astype(np.float32), row={i: i for i in range(n_items)}, state3=state3, profile=state3)
    r = pm.auc_suite(sem, pd.DataFrame(rows), seen, counts, n_boot=200)
    print({k: round(v["auc"], 3) for k, v in r.items() if isinstance(v, dict)})
    assert r["P1"]["auc"] > 0.75, r["P1"]
    assert 0.45 <= r["P2"]["auc"] <= 0.55 and r["matching_ok"], r["P2"]
    assert r["A"]["auc"] > 0.6, r["A"]
    assert {"A", "B", "C", "R", "P1", "P2"} <= set(r)


def e2e():
    subprocess.run([sys.executable, str(ROOT / "build_pop_matched_notebook.py")], check=True, cwd=ROOT)
    nb = json.loads((ROOT / "kaggle_popv2/kuairec/pop_matched_kuairec.ipynb").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        inp = td / "input" / "notebooks" / "owner" / "r3"; inp.mkdir(parents=True)
        tc, _, _ = build_tree(inp, structured=True)
        shutil.copytree(ROOT / "repo/src", tc / "src", ignore=shutil.ignore_patterns("__pycache__"))
        add_text_inputs(tc, 90, np.random.default_rng(1))
        work = td / "working"; work.mkdir()
        parts = []
        for cell in nb["cells"]:
            if cell["cell_type"] != "code":
                continue
            s = cell["source"]
            if s.startswith("%%writefile "):
                name, body = s.split("\n", 1); (work / name.split()[1]).write_text(body, encoding="utf-8"); continue
            s = (s.replace('Path("/kaggle/input"), Path("/kaggle/working")', f'Path(r"{td / "input"}"), Path(r"{work}")')
                  .replace("SEEDS = [101, 211, 307, 419, 523, 631, 743, 857, 967, 1087]", "SEEDS = [101, 211]"))
            parts.append(s)
        (work / "run.py").write_text("\n\n".join(parts), encoding="utf-8")
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(HERE), str(HERE / "fake_st")]))
        r = subprocess.run([sys.executable, "run.py"], cwd=work, capture_output=True, text=True, env=env, encoding="utf-8")
        print(r.stdout[-2500:])
        if r.returncode:
            print(r.stderr[-4000:]); raise SystemExit("POP-MATCHED NOTEBOOK FAILED")
        out = json.loads((work / "results/kuairec/v2_pop_matched.json").read_text())
        assert {"minilm_id", "mml12", "bgezh"} <= set(out)
        assert (work / "pop_matched_kuairec_results.zip").is_file()


if __name__ == "__main__":
    unit()
    e2e()
    print("ALL POP-MATCHED TESTS PASSED")
