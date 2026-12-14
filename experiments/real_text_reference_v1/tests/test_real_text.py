"""Tests for real_text.py and an end-to-end run of the generated KuaiRec text notebook (offline encoder).

Run: python tests/test_real_text.py   (from gate_variants_20261207/)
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
import real_text as rt  # noqa: E402
from test_dense_reference import build_tree, SEEDS, DS  # noqa: E402

CATS = ["美食", "游戏", "体育", "音乐", "旅行"]


def add_text_inputs(tc: Path, n_items: int, rng):
    """Caption file (Chinese, category-correlated) and a fake big_matrix aligned to the processed test split."""
    proc = tc / "data/processed" / DS
    items = pd.read_csv(proc / "items.csv")
    items["item_raw"] = items["item_id"] + 1000
    items.to_csv(proc / "items.csv", index=False)
    users = pd.read_csv(proc / "users.csv"); users["user_raw"] = users["user_id"] + 5000
    users.to_csv(proc / "users.csv", index=False)
    capdir = tc.parent.parent / "caps"; capdir.mkdir(parents=True)
    # Give items the category of the user group that consumes them most, so histories are
    # semantically predictive (as with real data) and the validity gate can pass.
    inter = pd.read_csv(proc / "interactions.csv")
    group = (inter.assign(g=inter["user_id"] % len(CATS)).groupby("item_id")["g"]
             .agg(lambda s: int(s.value_counts().idxmax())))
    rows = []
    for i in range(n_items):
        c = CATS[i % len(CATS)]
        rows.append({"video_id": i + 1000, "manual_cover_text": f"{c}精选", "caption": f"今天的{c}视频{i}",
                     "topic_tag": f"['{c}']", "first_level_category_name": c,
                     "second_level_category_name": c + "类", "third_level_category_name": "UNKNOWN"})
    pd.DataFrame(rows).to_csv(capdir / "kuairec_caption_category.csv", index=False, encoding="utf-8")
    test = pd.read_csv(proc / "splits/test.csv")
    bm = test.assign(user_id=test["user_id"] + 5000, video_id=test["item_id"] + 1000,
                     watch_ratio=rng.choice([0.5, 1.5, 2.5], size=len(test)))[["user_id", "video_id", "timestamp", "watch_ratio"]]
    bigdir = tc.parent.parent / "orig"; bigdir.mkdir(parents=True)
    bm.to_csv(bigdir / "big_matrix.csv", index=False)
    return proc, capdir / "kuairec_caption_category.csv", bigdir / "big_matrix.csv"


def unit_tests(proc, cap, big):
    items = pd.read_csv(proc / "items.csv")
    it = rt.build_item_text(items, pd.read_csv(cap))
    assert it["has_text"].all() and "今天的" in it["text"].iloc[0] and "UNKNOWN" not in it["text"].iloc[0]
    assert "1000" not in it["text"].iloc[0]  # no IDs in the text
    emb = rt.encode_texts(it["text"].tolist(), "fake")
    cc = rt.category_coherence(emb, it["first_level_category_name"], n_query=60, n_boot=200)
    assert cc["ratio"] > 2 and cc["diff_ci"][0] > 0, cc
    rnd = np.random.default_rng(0).normal(size=emb.shape).astype(np.float32)
    rnd /= np.linalg.norm(rnd, axis=1, keepdims=True)
    cr = rt.category_coherence(rnd, it["first_level_category_name"], n_query=60, n_boot=200)
    assert cr["ratio"] < 2, cr
    sp = rt.strict_test_positives(proc, big)
    assert sp["match_rate"] == 1.0 and sp["join"] == "user,item,timestamp"
    n2 = sum(len(v) for v in sp[2.0].values()); n1 = sum(len(v) for v in sp[1.0].values())
    assert 0 < n2 < n1
    tags = pd.DataFrame({"item_id": [0, 1, 2], "tags": ["9", "9|3", ""]})
    te = rt.tag_embeddings(tags)
    assert abs(float(te[0] @ te[1]) - 1 / np.sqrt(2)) < 1e-6 and np.linalg.norm(te[2]) == 0
    print("unit tests ok:", {"coherence": round(cc["ratio"], 2), "random": round(cr["ratio"], 2), "wr2_pos": n2, "wr1_pos": n1})


def e2e(td: Path, proc, cap, big):
    subprocess.run([sys.executable, str(ROOT / "build_text_notebook.py"), "--out_dir", "kaggle_text"], check=True, cwd=ROOT)
    nb = json.loads((ROOT / "kaggle_text/kuairec/real_text_kuairec.ipynb").read_text(encoding="utf-8"))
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
              .replace("N_DRAWS = 10_000", "N_DRAWS = 200"))
        parts.append(s)
    (work / "run.py").write_text("\n\n".join(parts), encoding="utf-8")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(HERE), str(HERE / "fake_st")]))
    r = subprocess.run([sys.executable, "run.py"], cwd=work, capture_output=True, text=True, env=env, encoding="utf-8")
    print(r.stdout[-3500:])
    if r.returncode:
        print(r.stderr[-4000:]); raise SystemExit("TEXT NOTEBOOK FAILED")
    res = work / "results/kuairec"
    for n in ("c1_coverage.json", "c2_validity.json", "c4_meta.json", "c4_strict_accuracy.csv", "run_record.json"):
        assert (res / n).is_file(), n
    dec = json.loads((res / "c2_validity.json").read_text())["decision"]
    if dec["chosen"]:
        for n in (f"partA_{dec['chosen']}_contrasts.csv", f"partB_{dec['chosen']}_summary.csv"):
            assert (res / n).is_file(), n
    print("C2 decision in e2e:", dec)


def main():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        inp = td / "input" / "notebooks" / "owner" / "r3"; inp.mkdir(parents=True)
        tc, _, _ = build_tree(inp, structured=True)
        shutil.copytree(ROOT / "repo/src", tc / "src", ignore=shutil.ignore_patterns("__pycache__"))
        proc, cap, big = add_text_inputs(tc, 90, np.random.default_rng(1))
        unit_tests(proc, cap, big)
        e2e(td, proc, cap, big)
    print("ALL REAL-TEXT TESTS PASSED")


if __name__ == "__main__":
    main()
