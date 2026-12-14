"""Execute the generated placebo notebooks (KuaiRec text mode, KuaiRand tag mode) on a fake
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
    nb = json.loads((ROOT / f"kaggle_heldout/{ds}/heldout_{ds}.ipynb").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        inp = td / "input" / "notebooks" / "owner" / "r3"; inp.mkdir(parents=True)
        tc, proc, idx = build_tree(inp, structured=True, **({} if ds == "kuairec" else {}))
        shutil.copytree(ROOT / "repo/src", tc / "src", ignore=shutil.ignore_patterns("__pycache__"))
        if ds == "kuairec":
            add_text_inputs(tc, 90, np.random.default_rng(1))
            u = pd.read_csv(proc / "users.csv"); it_ = pd.read_csv(proc / "items.csv"); rg = np.random.default_rng(3)
            smm = pd.DataFrame([(a, b, float(rg.choice([0.2, 1.0, 2.5]))) for a in u.user_raw[:40] for b in it_.item_raw],
                               columns=["user_id", "video_id", "watch_ratio"])
            smm.to_csv(tc.parent.parent / "orig" / "small_matrix.csv", index=False)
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
            print(r.stderr[-5000:]); raise SystemExit(f"HELDOUT NOTEBOOK FAILED ({ds})")
        res = work / "results" / DS
        import robust_criterion as rc
        rec = json.loads((res / "heldout_record.json").read_text())
        assert rec["n_strict_users"] > 0 and rec["n_small_users"] > 0, rec
        for s_ in SEEDS:
            g = pd.read_csv(res / "heldout" / f"seed_{s_}.csv.gz")
            assert {"strict_ndcg", "liked_share", "bgezh_r_tau", "mml12_r_tau", "bgezh_own", "bgezh_c_b"} <= set(g.columns)
            assert g["bgezh_r_tau"].notna().any() and g["liked_share"].notna().any() and g["strict_ndcg"].notna().any()
            unit = tc / "outputs" / DS / "seed_runs" / f"seed_{s_}" / REF
            rr = rc.run_seed(unit, proc, unit / "m3/candidates.jsonl", s_, sem, None, None)["rows"]
            gr = rr[rr.arm.str.startswith("G-grid@")].copy(); gr["a"] = gr.arm.str.slice(7).astype(float).round(2)
            m = g.merge(gr[["user_id", "a", "ndcg@10"]], on=["user_id", "a"], suffixes=("", "_rc"))
            assert len(m) == len(g), (len(m), len(g))
            d = float((m["ndcg@10"] - m["ndcg@10_rc"]).abs().max()); print("integrity", s_, d)
            assert d < 1e-9
        print(f"HELDOUT NOTEBOOK E2E PASSED ({ds})")


if __name__ == "__main__":
    subprocess.run([sys.executable, str(ROOT / "build_heldout_notebook.py")], check=True, cwd=ROOT)
    for ds in sys.argv[1:] or ["kuairec"]:
        run(ds)
