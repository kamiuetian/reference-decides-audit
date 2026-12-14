"""Execute the generated validity-hardening notebook (KuaiRec text mode) on a fake /kaggle/input tree."""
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
from test_dense_reference import build_tree, SEEDS, DS, REF  # noqa: E402
from test_real_text import add_text_inputs  # noqa: E402


def run():
    nb = json.loads((ROOT / "kaggle_validity_hard/kuairec/validity_hard_kuairec.ipynb").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        inp = td / "input" / "notebooks" / "owner" / "r3"; inp.mkdir(parents=True)
        tc, proc, idx = build_tree(inp, structured=True)
        shutil.copytree(ROOT / "repo/src", tc / "src", ignore=shutil.ignore_patterns("__pycache__"))
        add_text_inputs(tc, 90, np.random.default_rng(1))
        u = pd.read_csv(proc / "users.csv"); it_ = pd.read_csv(proc / "items.csv"); rg = np.random.default_rng(3)
        dur = {b: float(rg.integers(3000, 60000)) for b in it_.item_raw}
        smm = pd.DataFrame([(a, b, float(rg.choice([0.1, 0.4, 1.0, 2.5, 3.0])), dur[b]) for a in u.user_raw[:40] for b in it_.item_raw],
                           columns=["user_id", "video_id", "watch_ratio", "video_duration"])
        orig = tc.parent.parent / "orig"; orig.mkdir(parents=True, exist_ok=True)
        smm.to_csv(orig / "small_matrix.csv", index=False)
        days = pd.date_range("2020-06-01", periods=60)
        pd.DataFrame({"video_id": list(it_.item_raw) * 2,
                      "upload_dt": [str(days[int(rg.integers(0, 60))].date()) for _ in range(len(it_))] * 2}).to_csv(
            orig / "item_daily_features.csv", index=False)
        work = td / "working"; work.mkdir()
        parts = []
        for cell in nb["cells"]:
            if cell["cell_type"] != "code":
                continue
            s = cell["source"]
            if s.startswith("%%writefile "):
                name, body = s.split("\n", 1); (work / name.split()[1]).write_text(body, encoding="utf-8"); continue
            s = (s.replace('Path("/kaggle/input"), Path("/kaggle/working")', f'Path(r"{td / "input"}"), Path(r"{work}")')
                  .replace("SEEDS = [101, 211, 307, 419, 523, 631, 743, 857, 967, 1087]", f"SEEDS = {SEEDS}"))
            parts.append(s)
        (work / "run.py").write_text("\n\n".join(parts), encoding="utf-8")
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(HERE), str(HERE / "fake_st")]))
        r = subprocess.run([sys.executable, "run.py"], cwd=work, capture_output=True, text=True, env=env, encoding="utf-8")
        print(r.stdout[-4000:])
        if r.returncode:
            print(r.stderr[-5000:]); raise SystemExit("VALIDITY-HARD NOTEBOOK FAILED")
        res = json.loads((work / "results" / DS / "validity_hard.json").read_text())
        for tag in ("svd64", "minilm_id", "mml12", "bgezh"):
            assert {"w1", "w3", "w10", "wall", "AG", "SM", "SMD"} <= set(res[tag]), (tag, res[tag].keys())
            assert res[tag]["AG"] is not None
        assert "decision" in res and res["age_available"]
        print("VALIDITY-HARD NOTEBOOK E2E PASSED")


if __name__ == "__main__":
    subprocess.run([sys.executable, str(ROOT / "build_validity_hard_notebook.py")], check=True, cwd=ROOT)
    run()
