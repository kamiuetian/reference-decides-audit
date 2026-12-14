from __future__ import annotations

import argparse
import json
import pickle
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from rga.data.processed import load_processed, popularity_from_train, seen_items_from_train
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


def _shard_user_ids(user_ids: List[int], shard_id: int, num_shards: int, strategy: str) -> List[int]:
    user_ids = sorted(int(u) for u in user_ids)
    shard_id = int(shard_id)
    num_shards = int(num_shards)
    if num_shards <= 1:
        return user_ids
    if shard_id < 0 or shard_id >= num_shards:
        raise ValueError(f"shard_id must be in [0, num_shards). Got shard_id={shard_id}, num_shards={num_shards}")
    if strategy == "stride":
        return user_ids[shard_id::num_shards]
    if strategy == "contiguous":
        n = len(user_ids)
        chunk = (n + num_shards - 1) // num_shards
        start = shard_id * chunk
        end = min(n, start + chunk)
        return user_ids[start:end]
    raise ValueError(f"Unknown strategy: {strategy}")


def _build_user_items(train):
    try:
        import scipy.sparse as sp
        n_users = int(train["user_id"].max()) + 1
        n_items = int(train["item_id"].max()) + 1
        u = train["user_id"].to_numpy(dtype=np.int32, copy=False)
        i = train["item_id"].to_numpy(dtype=np.int32, copy=False)
        data = np.ones_like(u, dtype=np.float32)
        return sp.csr_matrix((data, (u, i)), shape=(n_users, n_items), dtype=np.float32)
    except Exception as e:
        print(f"[eval_baselines] Could not build sparse user_items matrix ({e}); falling back to per-user recommend")
        return None


def _dense_ids_to_dict(ids, user_ids: List[int], kmax: int) -> Dict[int, List[int]]:
    arr = np.asarray(ids)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    recs_per_user: Dict[int, List[int]] = {}
    if arr.shape[0] == len(user_ids):
        for row_idx, u in enumerate(user_ids):
            recs_per_user[int(u)] = [int(x) for x in arr[row_idx, :kmax].tolist() if int(x) >= 0]
        return recs_per_user
    for u in user_ids:
        recs_per_user[int(u)] = [int(x) for x in arr[int(u), :kmax].tolist() if int(x) >= 0]
    return recs_per_user


def _safe_mean(vals: List[float]) -> float:
    vals = [float(v) for v in vals if np.isfinite(v)]
    return float(np.mean(vals)) if vals else float("nan")


def _semantic_extras_for_user(u: int, recs: List[int], seen_set: set[int], emb_map, feat_map) -> Dict[str, float]:
    uvec = user_profile_embedding(int(u), seen_set, emb_map)
    sem_scores = semantic_scores_to_user(recs, uvec, emb_map)
    avg_c, hi_c = semantic_conflict(recs, None, sem_scores)
    return {
        "semantic_coherence": semantic_coherence(recs, emb_map),
        "embedding_ild": embedding_ild(recs, emb_map),
        "category_ild": category_ild(recs, feat_map),
        "avg_conflict": avg_c,
        "high_conflict_rate": hi_c,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate baseline recommender (optionally sharded)")
    p.add_argument("--processed_dir", type=str, required=True)
    p.add_argument("--model_path", type=str, required=True)
    p.add_argument("--model", choices=["pop", "itemknn", "als", "bprmf"], required=True)
    p.add_argument("--exp_id", type=str, default="m2")
    p.add_argument("--log_dir", type=str, default="outputs")
    p.add_argument("--k_list", type=int, nargs="+", default=[5, 10])
    p.add_argument("--index_dir", type=str, default=None, help="Optional embeddings dir for semantic/ILD diagnostics")
    p.add_argument("--max_users", type=int, default=None)
    p.add_argument("--skip_per_user", action="store_true")
    p.add_argument("--no_ci", action="store_true")
    p.add_argument("--n_boot", type=int, default=1000)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--shard_id", type=int, default=0)
    p.add_argument("--shard_strategy", choices=["stride", "contiguous"], default="stride")
    args = p.parse_args()

    with open(args.model_path, "rb") as f:
        model = pickle.load(f)

    users, items, inter, train, val, test = load_processed(args.processed_dir)
    seen = seen_items_from_train(train)
    pop = popularity_from_train(train).to_dict()
    positives = {int(u): set(int(i) for i in g["item_id"].tolist()) for u, g in test.groupby("user_id")}

    if args.max_users is not None and args.max_users > 0 and len(positives) > args.max_users:
        rng = np.random.default_rng(42)
        keep = rng.choice(list(positives.keys()), size=int(args.max_users), replace=False).tolist()
        positives = {u: positives[u] for u in keep}

    user_ids_all = list(positives.keys())
    user_ids = _shard_user_ids(user_ids_all, args.shard_id, args.num_shards, args.shard_strategy)
    positives = {u: positives[u] for u in user_ids}

    kmax = max(args.k_list)
    user_items = _build_user_items(train)
    recs_per_user: Dict[int, List[int]] = {}

    if args.num_shards <= 1 and args.max_users is None and (user_items is not None) and hasattr(model, "recommend_all"):
        try:
            ids = model.recommend_all(user_items, N=kmax)
            recs_per_user = _dense_ids_to_dict(ids, user_ids, kmax)
        except Exception as e:
            print(f"[eval_baselines] recommend_all failed ({e}); trying recommend_for_users")

    if (not recs_per_user) and (user_items is not None) and hasattr(model, "recommend_for_users"):
        try:
            recs_per_user = model.recommend_for_users(user_ids, user_items, N=kmax)
        except Exception as e:
            print(f"[eval_baselines] recommend_for_users failed ({e}); falling back to per-user recommend")
            recs_per_user = {}

    if not recs_per_user:
        for u in user_ids:
            recs = model.recommend(int(u), seen.get(int(u), set()), kmax)
            recs_per_user[int(u)] = [int(x) for x in recs[:kmax] if int(x) >= 0]

    emb_map = load_embedding_map(args.index_dir, args.processed_dir)
    feat_map = item_feature_sets(args.processed_dir)
    extras: Dict[int, Dict[str, float]] = {}
    for u, recs in recs_per_user.items():
        extras[int(u)] = _semantic_extras_for_user(int(u), recs[:kmax], seen.get(int(u), set()), emb_map, feat_map)

    metrics = aggregate_at_ks(recs_per_user, positives, args.k_list, pop)
    metrics["catalog_coverage"] = catalog_coverage(recs_per_user, int(len(items)))
    for key in ["semantic_coherence", "embedding_ild", "category_ild", "avg_conflict", "high_conflict_rate"]:
        metrics[key] = _safe_mean([v.get(key, np.nan) for v in extras.values()])

    base_dir = Path(args.log_dir) / args.exp_id / "baselines" / args.model
    out_dir = base_dir / "shards" / f"{int(args.shard_id):02d}_of_{int(args.num_shards):02d}" if args.num_shards > 1 else base_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        **metrics,
        "timestamp": int(time.time()),
        "n_users_eval": int(len(user_ids)),
        "n_items_catalog": int(len(items)),
        "shard_id": int(args.shard_id),
        "num_shards": int(args.num_shards),
        "shard_strategy": str(args.shard_strategy),
        "diagnostics_version": "publishability_cleanup_v3",
    }
    (out_dir / "metrics.json").write_text(json.dumps(payload, indent=2))

    if not args.skip_per_user:
        dfu = per_user_metrics(recs_per_user, positives, args.k_list, pop)
        for key in ["semantic_coherence", "embedding_ild", "category_ild", "avg_conflict", "high_conflict_rate"]:
            dfu[key] = dfu["user_id"].map(lambda u: extras.get(int(u), {}).get(key, np.nan))
        dfu["top_items"] = dfu["user_id"].map(lambda u: json.dumps([int(i) for i in recs_per_user.get(int(u), [])[:kmax]]))
        per_user_path = out_dir / "per_user_metrics.csv"
        dfu.to_csv(per_user_path, index=False)
        if not args.no_ci:
            subprocess.run([
                sys.executable, "tools/bootstrap_ci.py",
                "--per_user_csv", str(per_user_path),
                "--out_json", str(out_dir / "ci_95.json"),
                "--n_boot", str(args.n_boot),
                "--n_items", str(int(len(items))),
            ], check=True)

    print(f"[OK] wrote -> {out_dir}")


if __name__ == "__main__":
    main()
