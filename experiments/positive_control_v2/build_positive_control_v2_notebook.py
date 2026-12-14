"""Build the two Kaggle notebooks (A1, A2) of EXPERIMENT_PLAN_positive_control_v2.md, KuaiRec.

Reuses build_validity_hard_notebook.notebook (inputs, module integrity, embeddings) with a different run cell.
Usage: python build_positive_control_v2_notebook.py --out_dir kaggle_positive_control_v2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import build_text_notebook as bt
import build_validity_hard_notebook as vhb

HERE = Path(__file__).resolve().parent
KERNELS = {"A1": "muhammadkamrancs/salsarec-kuairec-posctrl-a1-v1", "A2": "muhammadkamrancs/salsarec-kuairec-posctrl-a2-v1"}

RUN = '''import pop_matched as pm, placebo as pl, validity_hard as vh, positive_control_v2 as pc
importlib.reload(pm); importlib.reload(pl); importlib.reload(vh); importlib.reload(pc)
from rga.data.processed import load_processed, seen_items_from_train, popularity_from_train
_, _, _, TRAIN, VAL, TEST = load_processed(PROC)
SEEN = seen_items_from_train(TRAIN)
cnt = lambda df: {int(k): int(v) for k, v in popularity_from_train(df).to_dict().items()}
COUNTS = cnt(TRAIN)
ITEMS_RAW = pd.read_csv(PROC / "items.csv")
ROW = pc.item_rows(ITEMS_RAW)
OUT = {"plan_sha256": VH_PLAN_SHA256, "module_sha": VH_MODULE_SHA, "part": PART}
def save():
    (RESULTS / f"pc2_{PART}.json").write_text(json.dumps(OUT, indent=1, default=float))
def run(variant, name, sem, test, seen, counts):
    t1 = time.time(); r = pm.auc_suite(sem, test, seen, counts)
    OUT.setdefault(variant, {})[name] = {k: r[k] for k in ("R", "A", "B", "P1", "P2") if k in r}
    print(variant, name, {k: (round(v["auc"], 4), [round(x, 4) for x in v["ci"]]) for k, v in OUT[variant][name].items()},
          f"{time.time()-t1:.0f}s", flush=True)
    save()
REFS = ("minilm_id", "mml12", "bgezh")
if PART == "A1":
    it, us = pc.svd_factors(ITEMS_RAW, TRAIN); np.save(RESULTS / "emb_svd64.npy", it)
    WARM = pc.warm_items(TRAIN); OUT["n_warm_items"] = len(WARM); OUT["n_items"] = len(ROW)
    mf = pc.ScoreSem(item=it, row=ROW, state3=us)
    run("mf", "mf", mf, TEST, SEEN, COUNTS)
    run("warm", "mf", pc.restrict(mf, WARM), TEST, SEEN, COUNTS)
    run("warm", "svd64", pc.restrict(dr.load_semantics(PROC, RESULTS / "emb_svd64.npy"), WARM), TEST, SEEN, COUNTS)
    for tag in REFS:
        run("warm", tag, pc.restrict(dr.load_semantics(PROC, EMBS[tag]), WARM), TEST, SEEN, COUNTS)
    # completion of the validity-hardening study (cd72b5a) for bgezh
    base = dr.load_semantics(PROC, EMBS["bgezh"]); comp = {}
    t1 = time.time(); s = pm.auc_suite(vh.with_window(base, TRAIN, None), TEST, SEEN, COUNTS)
    comp["wall"] = {k: s[k] for k in ("R", "A", "B", "P1", "P2") if k in s}; print("bgezh wall", comp["wall"]["R"], comp["wall"]["A"], f"{time.time()-t1:.0f}s", flush=True)
    sem3 = vh.with_window(base, TRAIN, 3)
    DAILY = sorted(INPUT.rglob("item_daily_features.csv"))
    DAYS = vh.upload_days(DAILY[0], ITEMS_RAW) if DAILY else None
    comp["AG"] = vh.age_pop_auc(sem3, TEST, SEEN, COUNTS, DAYS) if DAYS is not None else None
    SMALL = sorted(INPUT.rglob("small_matrix.csv")); assert SMALL, "small_matrix.csv not found"
    comp["SM"] = pl.small_matrix_auc(sem3, pl.small_matrix_pairs(PROC, SMALL[0], seen=SEEN), COUNTS)
    SMD_PAIRS, _ = vh.duration_stratified_pairs(PROC, SMALL[0], SEEN)
    comp["SMD"] = pl.small_matrix_auc(sem3, SMD_PAIRS, COUNTS)
    OUT["completion_bgezh"] = comp; save()
    print("bgezh AG/SM/SMD", None if comp["AG"] is None else comp["AG"]["auc"], comp["SM"]["auc"], comp["SMD"]["auc"], flush=True)
else:
    HIST = pd.concat([TRAIN, VAL], ignore_index=True)
    SEEN_TV, COUNTS_TV = seen_items_from_train(HIST), cnt(HIST)
    it, us = pc.svd_factors(ITEMS_RAW, HIST); np.save(RESULTS / "emb_svd64_tv.npy", it)
    run("teststart", "mf", pc.ScoreSem(item=it, row=ROW, state3=us), TEST, SEEN_TV, COUNTS_TV)
    run("teststart", "svd64", vh.with_window(dr.load_semantics(PROC, RESULTS / "emb_svd64_tv.npy"), HIST, 3), TEST, SEEN_TV, COUNTS_TV)
    for tag in REFS:
        run("teststart", tag, vh.with_window(dr.load_semantics(PROC, EMBS[tag]), HIST, 3), TEST, SEEN_TV, COUNTS_TV)
    TR80, HELD = pc.holdout_split(TRAIN)
    OUT["holdout_sizes"] = {"history": len(TR80), "held": len(HELD), "users": int(HELD.user_id.nunique())}
    SEEN80, COUNTS80 = seen_items_from_train(TR80), cnt(TR80)
    it, us = pc.svd_factors(ITEMS_RAW, TR80); np.save(RESULTS / "emb_svd64_ho.npy", it)
    run("holdout", "mf", pc.ScoreSem(item=it, row=ROW, state3=us), HELD, SEEN80, COUNTS80)
    run("holdout", "svd64", vh.with_window(dr.load_semantics(PROC, RESULTS / "emb_svd64_ho.npy"), TR80, 3), HELD, SEEN80, COUNTS80)
for f in RESULTS.glob("emb_*.npy"):
    f.unlink()
shutil.make_archive(str(WORK / f"pc2_{PART}_results"), "zip", RESULTS)
print("done", f"{time.time()-T0:.0f}s")'''


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out_dir", default="kaggle_positive_control_v2"); a = ap.parse_args()
    vhb.MODULES = ("pop_matched.py", "placebo.py", "validity_hard.py", "positive_control_v2.py")
    vhb.PLAN = HERE / "EXPERIMENT_PLAN_positive_control_v2.md"
    c = bt.CFG["kuairec"]
    for part, kid in KERNELS.items():
        vhb.RUN = f"PART = {part!r}\n" + RUN
        nb = vhb.notebook()
        nb["cells"][0]["source"] = (nb["cells"][0]["source"].replace("validity hardening", f"positive control v2 ({part})")
                                    .replace("EXPERIMENT_PLAN_validity_hard.md", "EXPERIMENT_PLAN_positive_control_v2.md"))
        d = HERE / a.out_dir / part.lower(); d.mkdir(parents=True, exist_ok=True)
        (d / f"posctrl_{part.lower()}.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
        (d / "kernel-metadata.json").write_text(json.dumps({
            "id": kid, "title": f"SALSARec kuairec posctrl {part.lower()} v1", "code_file": f"posctrl_{part.lower()}.ipynb",
            "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False,
            "enable_internet": c["internet"], "dataset_sources": c["dataset_sources"], "kernel_sources": c["kernel_sources"],
            "competition_sources": [], "model_sources": []}, indent=1), encoding="utf-8")
        print(d)


if __name__ == "__main__":
    main()
