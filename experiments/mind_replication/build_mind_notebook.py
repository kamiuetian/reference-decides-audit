"""Build the Kaggle notebook of EXPERIMENT_PLAN_mind_replication.md. Usage: python build_mind_notebook.py --out_dir kaggle_mind"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLAN = HERE / "EXPERIMENT_PLAN_mind_replication.md"
KERNEL = "muhammadkamrancs/salsarec-mind-replication-v1"


def norm_sha(t):
    return hashlib.sha256(t.replace("\r\n", "\n").rstrip().encode("utf-8")).hexdigest()


def code(t):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t}


def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t}


def notebook():
    src = (HERE / "mind_replication.py").read_text(encoding="utf-8")
    plan_sha = hashlib.sha256(PLAN.read_bytes()).hexdigest()
    cells = [md(f"# SALSARec audit replication on MIND-small\n\nProtocol `EXPERIMENT_PLAN_mind_replication.md` (SHA-256 `{plan_sha}`)."),
             code("%%writefile mind_replication.py\n" + src),
             code(f'''import hashlib, json, time, shutil, importlib
from pathlib import Path
import numpy as np, pandas as pd
PLAN_SHA256 = {plan_sha!r}
MODULE_SHA = {norm_sha(src)!r}
t = Path("mind_replication.py").read_text(encoding="utf-8").replace("\\r\\n", "\\n").rstrip()
assert hashlib.sha256(t.encode("utf-8")).hexdigest() == MODULE_SHA, "module drift"
import mind_replication as mr
T0 = time.time()
DATA = sorted(Path("/kaggle/input").rglob("MINDsmall_train/news.tsv"))[0].parent
OUT = Path("/kaggle/working/results"); OUT.mkdir(parents=True, exist_ok=True)
print("data", DATA)'''),
             md("## Encode item text (all-MiniLM-L6-v2, title. abstract)"),
             code('''news, _ = mr.load(DATA)
news = news.drop_duplicates("nid").reset_index(drop=True)
texts = (news["title"].fillna("") + ". " + news["abstract"].fillna("")).tolist()
from sentence_transformers import SentenceTransformer
enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
EMB = enc.encode(texts, batch_size=256, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
print("embeddings", EMB.shape, f"{time.time()-T0:.0f}s")'''),
             md("## Run all checks"),
             code('''rec = mr.run(DATA, OUT, EMB, log=print)
rec["plan_sha256"] = PLAN_SHA256; rec["module_sha"] = MODULE_SHA; rec["encoder"] = "sentence-transformers/all-MiniLM-L6-v2"
(OUT / "record.json").write_text(json.dumps(rec, indent=1, default=float))
print(pd.read_csv(OUT / "contrasts.csv").round(4).to_string(index=False))
for f in OUT.glob("*.npy"):
    f.unlink()
shutil.make_archive("/kaggle/working/mind_replication_results", "zip", OUT)
print("done", f"{time.time()-T0:.0f}s")''')]
    for c in cells:
        c["id"] = hashlib.sha256(json.dumps(c["source"]).encode()).hexdigest()[:8]
        if c["cell_type"] == "code" and not c["source"].startswith("%%"):
            compile(c["source"], c["id"], "exec")
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out_dir", default="kaggle_mind"); a = ap.parse_args()
    d = HERE / a.out_dir; d.mkdir(parents=True, exist_ok=True)
    (d / "mind_replication.ipynb").write_text(json.dumps(notebook(), indent=1), encoding="utf-8")
    (d / "kernel-metadata.json").write_text(json.dumps({
        "id": KERNEL, "title": "SALSARec mind replication v1", "code_file": "mind_replication.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False,
        "enable_internet": True, "dataset_sources": ["arashnic/mind-news-dataset"], "kernel_sources": [],
        "competition_sources": [], "model_sources": []}, indent=1), encoding="utf-8")
    print(d)


if __name__ == "__main__":
    main()
