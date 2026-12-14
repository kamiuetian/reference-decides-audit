from __future__ import annotations
import argparse, json, pickle, subprocess, sys, time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from rga.data.processed import load_processed, seen_items_from_train, popularity_from_train, build_user_histories
from rga.eval.metrics import aggregate_at_ks
from rga.eval.per_user import per_user_metrics
from rga.eval.semantic import (
    load_embedding_map,
    semantic_coherence,
    embedding_ild,
    user_profile_embedding,
    semantic_scores_to_user,
    semantic_conflict,
    catalog_coverage,
    item_feature_sets,
    category_ild,
)


def _safe_mean(vals: List[float]) -> float:
    vals = [float(v) for v in vals if np.isfinite(v)]
    return float(np.mean(vals)) if vals else float("nan")


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate SASRecTiny baseline with paper-grade diagnostics")
    p.add_argument("--processed_dir", type=str, required=True)
    p.add_argument("--model_path", type=str, required=True)
    p.add_argument("--exp_id", type=str, default="m2")
    p.add_argument("--log_dir", type=str, default="outputs")
    p.add_argument("--k_list", type=int, nargs="+", default=[5, 10])
    p.add_argument("--dump_per_user", action="store_true", default=True)
    p.add_argument("--n_boot", type=int, default=1000)
    p.add_argument("--index_dir", type=str, default=None, help="Optional embeddings dir for semantic diagnostics")
    args = p.parse_args()

    with open(args.model_path, "rb") as f:
        model = pickle.load(f)

    users, items, inter, train, val, test = load_processed(args.processed_dir)
    histories = build_user_histories(train)
    seen = seen_items_from_train(train)
    pop = popularity_from_train(train).to_dict()
    positives = {int(u): set(int(i) for i in g["item_id"].tolist()) for u, g in test.groupby("user_id")}

    kmax = max(args.k_list)
    emb_map = load_embedding_map(args.index_dir, args.processed_dir)
    feat_map = item_feature_sets(args.processed_dir)
    recs_per_user: Dict[int, List[int]] = {}
    extras: Dict[int, Dict[str, float]] = {}

    for u in positives.keys():
        hist = histories.get(int(u), [])
        recs = model.recommend(int(u), seen.get(int(u), set()), kmax, hist)
        recs = [int(x) for x in recs[:kmax]]
        recs_per_user[int(u)] = recs
        uvec = user_profile_embedding(int(u), seen.get(int(u), set()), emb_map)
        sem_scores = semantic_scores_to_user(recs, uvec, emb_map)
        avg_c, hi_c = semantic_conflict(recs, None, sem_scores)
        extras[int(u)] = {
            "semantic_coherence": semantic_coherence(recs, emb_map),
            "embedding_ild": embedding_ild(recs, emb_map),
            "category_ild": category_ild(recs, feat_map),
            "avg_conflict": avg_c,
            "high_conflict_rate": hi_c,
        }

    metrics = aggregate_at_ks(recs_per_user, positives, args.k_list, pop)
    metrics["catalog_coverage"] = catalog_coverage(recs_per_user, int(len(items)))
    for key in ["semantic_coherence", "embedding_ild", "category_ild", "avg_conflict", "high_conflict_rate"]:
        metrics[key] = _safe_mean([v.get(key, np.nan) for v in extras.values()])

    out_dir = Path(args.log_dir) / args.exp_id / "baselines" / "sasrec"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "metrics.json"
    payload = dict(metrics)
    payload.update({
        "timestamp": int(time.time()),
        "n_users_eval": int(len(positives)),
        "n_items_catalog": int(len(items)),
        "model_epochs": int(getattr(model, "epochs", -1)),
        "model_dim": int(getattr(model, "dim", -1)),
        "model_layers": int(getattr(model, "n_layers", -1)),
        "diagnostics_version": "publishability_cleanup_v3",
    })
    out_path.write_text(json.dumps(payload, indent=2))

    if args.dump_per_user:
        dfu = per_user_metrics(recs_per_user, positives, args.k_list, pop)
        for key in ["semantic_coherence", "embedding_ild", "category_ild", "avg_conflict", "high_conflict_rate"]:
            dfu[key] = dfu["user_id"].map(lambda u: extras.get(int(u), {}).get(key, np.nan))
        dfu["top_items"] = dfu["user_id"].map(lambda u: json.dumps([int(i) for i in recs_per_user.get(int(u), [])[:kmax]]))
        per_user_path = out_dir / "per_user_metrics.csv"
        dfu.to_csv(per_user_path, index=False)
        subprocess.run([
            sys.executable, "tools/bootstrap_ci.py",
            "--per_user_csv", str(per_user_path),
            "--out_json", str(out_dir / "ci_95.json"),
            "--n_boot", str(args.n_boot),
            "--n_items", str(int(len(items))),
        ], check=True)

    print(f"[SASRecTiny] metrics -> {out_path}")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
