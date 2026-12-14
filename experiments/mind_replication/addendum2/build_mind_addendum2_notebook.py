"""Build the Kaggle notebook of EXPERIMENT_PLAN_mind_addendum2.md. Usage: python build_mind_addendum_notebook.py"""
import hashlib, json
from pathlib import Path
import build_mind_notebook as bm

HERE = Path(__file__).resolve().parent
PLAN = HERE / "EXPERIMENT_PLAN_mind_addendum2.md"
KERNEL = "muhammadkamrancs/salsarec-mind-addendum2-v1"


def notebook():
    s1 = (HERE / "mind_replication.py").read_text(encoding="utf-8"); s2 = (HERE / "mind_addendum2.py").read_text(encoding="utf-8")
    sha = hashlib.sha256(PLAN.read_bytes()).hexdigest()
    cells = [bm.md(f"# MIND addendum: Check 3 on warm candidates\n\nProtocol `EXPERIMENT_PLAN_mind_addendum2.md` (SHA-256 `{sha}`)."),
             bm.code("%%writefile mind_replication.py\n" + s1), bm.code("%%writefile mind_addendum2.py\n" + s2),
             bm.code(f'''import hashlib, json, time, shutil
from pathlib import Path
import numpy as np
PLAN_SHA256 = {sha!r}
SHA = {{"mind_replication.py": {bm.norm_sha(s1)!r}, "mind_addendum2.py": {bm.norm_sha(s2)!r}}}
for n, h in SHA.items():
    t = Path(n).read_text(encoding="utf-8").replace("\\r\\n", "\\n").rstrip()
    assert hashlib.sha256(t.encode("utf-8")).hexdigest() == h, n
import mind_replication as mr, mind_addendum2 as ma
T0 = time.time()
DATA = sorted(Path("/kaggle/input").rglob("MINDsmall_train/news.tsv"))[0].parent
OUT = Path("/kaggle/working/results"); OUT.mkdir(parents=True, exist_ok=True)
news, _ = mr.load(DATA)
news = news.drop_duplicates("nid").reset_index(drop=True)
texts = (news["title"].fillna("") + ". " + news["abstract"].fillna("")).tolist()
from sentence_transformers import SentenceTransformer
EMB = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2").encode(texts, batch_size=256, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
rec = ma.run(DATA, OUT, EMB)
rec["plan_sha256"] = PLAN_SHA256; rec["module_sha"] = SHA
(OUT / "addendum2_record.json").write_text(json.dumps(rec, indent=1, default=float))
shutil.make_archive("/kaggle/working/mind_addendum2_results", "zip", OUT)
print("done", f"{{time.time()-T0:.0f}}s")''')]
    for c in cells:
        c["id"] = hashlib.sha256(json.dumps(c["source"]).encode()).hexdigest()[:8]
        if c["cell_type"] == "code" and not c["source"].startswith("%%"):
            compile(c["source"], c["id"], "exec")
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    d = HERE / "kaggle_mind_addendum2"; d.mkdir(exist_ok=True)
    (d / "mind_addendum2.ipynb").write_text(json.dumps(notebook(), indent=1), encoding="utf-8")
    (d / "kernel-metadata.json").write_text(json.dumps({"id": KERNEL, "title": "SALSARec mind addendum2 v1", "code_file": "mind_addendum2.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False, "enable_internet": True,
        "dataset_sources": ["arashnic/mind-news-dataset"], "kernel_sources": [], "competition_sources": [], "model_sources": []}, indent=1), encoding="utf-8")
    print(d)
