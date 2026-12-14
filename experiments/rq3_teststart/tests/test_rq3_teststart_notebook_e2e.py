"""Execute the generated RQ3 test-start notebooks (KuaiRec text mode, KuaiRand tag mode with a fake random log)
on a fake /kaggle/input tree. The archived Part B summary is replaced by one computed here on the same tree."""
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
    nb = json.loads((ROOT / f"kaggle_rq3_teststart/{ds}/rq3_teststart_{ds}.ipynb").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        inp = td / "input" / "notebooks" / "owner" / "r3"; inp.mkdir(parents=True)
        tc, proc, idx = build_tree(inp, structured=True)
        shutil.copytree(ROOT / "repo/src", tc / "src", ignore=shutil.ignore_patterns("__pycache__"))
        rng = np.random.default_rng(5)
        if ds == "kuairec":
            add_text_inputs(tc, 90, np.random.default_rng(1))
            items = pd.read_csv(proc / "items.csv")
            items["item_features"] = [f"feat=[{i % 4}, {(i // 4) % 3 + 10}]" for i in items.item_id]
            items.to_csv(proc / "items.csv", index=False)
        else:
            items = pd.read_csv(proc / "items.csv")
            items["tags"] = [",".join(str(t) for t in rng.choice(12, size=2, replace=False)) for _ in range(len(items))]
            items["item_raw"] = items["item_id"] + 1000
            items.to_csv(proc / "items.csv", index=False)
            users = pd.read_csv(proc / "users.csv"); users["user_raw"] = users["user_id"] + 5000
            users.to_csv(proc / "users.csv", index=False)
            rows = []
            for u in users.user_id:
                for i in rng.choice(len(items), size=15, replace=False):
                    lab = int(rng.random() < (0.6 if i % 5 == u % 5 else 0.2))
                    rows.append({"user_id": u + 5000, "video_id": int(i) + 1000, "time_ms": int(6000 + rng.integers(0, 3000)),
                                 "is_click": lab, "long_view": 0, "is_like": 0, "is_hate": 0})
            ddir = td / "input" / "datasets" / "x" / "kuairand1k"; ddir.mkdir(parents=True)
            pd.DataFrame(rows).to_csv(ddir / "log_random_4_22_to_5_08_1k.csv", index=False)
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
                s = s.replace('if DATASET == "kuairand":', "if True:").replace('if DATASET == "kuairec":', "if False:")
            s = re.sub(r"ARCHIVED = pd\.read_csv\(io\.StringIO\(.*?\)\)\n", lambda m: f'ARCHIVED = pd.read_csv(r"{arch_path}")\n', s, flags=re.S)
            parts.append(s)
        (work / "run.py").write_text("\n\n".join(parts), encoding="utf-8")
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(HERE), str(HERE / "fake_st")]))
        r = subprocess.run([sys.executable, "run.py"], cwd=work, capture_output=True, text=True, env=env, encoding="utf-8")
        print(r.stdout[-4000:])
        if r.returncode:
            print(r.stderr[-6000:]); raise SystemExit(f"RQ3 TESTSTART NOTEBOOK FAILED ({ds})")
        res = work / "results" / DS
        rec = json.loads((res / "run_record.json").read_text())
        names = ["rid", "perm", "gauss"] + (["cat"] if ds == "kuairec" else ["tags"])
        for n in names:
            assert (res / n / "primary_contrasts.csv").is_file(), n
            assert len(pd.read_csv(res / n / "primary_contrasts.csv")) == 10, n
        for k in ("perm", "gauss"):
            assert rec["runs"][k]["decision"]["verdict"] and rec["runs"][k]["decision_cq"]["verdict"]
        assert "no_train_interaction" in rec["cold_share"]
        if ds == "kuairand":
            for setname in ("warm", "all"):
                d = rec["random"][setname]
                assert d["summary"]["n_users"] > 0 and "verdict" in d["decision"], d
                assert {"svd64", "mf", "minilm_id", "tags", "minilm_id_perm", "tags_gauss", "pop"} <= set(d["summary"])
            print("random decision", rec["random"]["warm"]["decision"])
        assert (work / f"rq3_teststart_{DS}_results.zip").is_file()
        assert not list(work.glob("*.npy"))
        print(f"RQ3 TESTSTART NOTEBOOK E2E PASSED ({ds})")


if __name__ == "__main__":
    subprocess.run([sys.executable, str(ROOT / "build_rq3_teststart_notebook.py")], check=True, cwd=ROOT)
    for d in sys.argv[1:] or ["kuairand", "kuairec"]:
        run(d)
