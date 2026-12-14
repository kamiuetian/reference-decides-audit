# FINALIZE_KUAIREC_V8: resume-safe KuaiRec finalization utilities.
from __future__ import annotations
import argparse
import os
import json
import pickle
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from rga.ann.index import BruteForceANN, FaissANN
from rga.data.processed import load_processed, build_user_histories, seen_items_from_train, popularity_from_train


def _load_index(index_dir: Path):
    meta = json.loads((index_dir / "meta.json").read_text())
    idx_type = meta.get("type")
    embeddings_path = index_dir / "embeddings.npy"
    force_brute = os.environ.get("RGA_FORCE_BRUTE_ANN", "0").strip().lower() in {"1", "true", "yes", "y"}
    allow_fallback = os.environ.get("RGA_FAISS_FALLBACK_TO_BRUTE", "1").strip().lower() not in {"0", "false", "no", "n"}

    if idx_type == "bruteforce":
        print("[M3] Using BruteForceANN index.")
        return BruteForceANN.load(index_dir), meta
    elif idx_type == "faiss":
        if force_brute and embeddings_path.exists():
            print("[M3] FAISS index metadata found, but RGA_FORCE_BRUTE_ANN=1; using saved embeddings with BruteForceANN.")
            meta = dict(meta)
            meta["runtime_index_type"] = "bruteforce_fallback"
            meta["fallback_reason"] = "RGA_FORCE_BRUTE_ANN"
            return BruteForceANN.load(index_dir), meta
        print("[M3] Using FAISS index (GPU if available).")
        try:
            return FaissANN.load(index_dir), meta
        except Exception as exc:
            if allow_fallback and embeddings_path.exists():
                print(f"[M3] Could not load FAISS index ({exc}); falling back to BruteForceANN from saved embeddings.npy.")
                meta = dict(meta)
                meta["runtime_index_type"] = "bruteforce_fallback"
                meta["fallback_reason"] = str(exc)[:500]
                return BruteForceANN.load(index_dir), meta
            raise
    else:
        raise RuntimeError(f"Unknown index type in meta.json: {idx_type}")


def _normalize_scores(scores: Dict[int, float]) -> Dict[int, float]:
    if not scores:
        return {}
    vals = np.asarray(list(scores.values()), dtype=float)
    mx = float(vals.max())
    mn = float(vals.min())
    rng = mx - mn
    if rng <= 1e-9:
        return {int(k): 0.0 for k in scores.keys()}
    return {int(k): float((v - mn) / rng) for k, v in scores.items()}


def _topk_dict(scores: Dict[int, float], k: int, exclude: set[int]) -> List[int]:
    if k <= 0:
        return []
    ranked = [
        int(i) for i, _ in sorted(
            ((int(i), float(s)) for i, s in scores.items() if int(i) not in exclude),
            key=lambda x: (-x[1], x[0]),
        )
    ]
    return ranked[:k]


def _load_cf_model(path: str | None):
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"CF model not found: {p}")
    with p.open("rb") as f:
        return pickle.load(f)


def _ann_seed_scores(
    *,
    index,
    embs: np.ndarray,
    itemid_to_row: Dict[int, int],
    row_to_itemid: np.ndarray,
    seeds: List[int],
    per_item_neighbors: int,
) -> tuple[Dict[int, float], float]:
    seed_rows = [itemid_to_row[it] for it in seeds if it in itemid_to_row]
    if not seed_rows:
        return {}, 0.0
    seed_embs = embs[seed_rows]
    q = seed_embs.mean(axis=0, keepdims=True)
    q = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-9)
    idxs, scores = index.search(q.astype(np.float32), per_item_neighbors)
    ann_scores: Dict[int, float] = {}
    vals: List[float] = []
    for row_idx, s in zip(idxs[0].tolist(), scores[0].tolist()):
        if int(row_idx) < 0:
            continue
        item_id = int(row_to_itemid[int(row_idx)])
        s = float(s)
        ann_scores[item_id] = max(s, ann_scores.get(item_id, s))
        vals.append(s)
    conf = float(np.mean(vals[: min(5, len(vals))])) if vals else 0.0
    return ann_scores, conf


def _cf_seed_scores(
    cf_model,
    user_id: int,
    seeds: List[int],
    seen: set[int],
    candidate_filter: set[int] | None = None,
    recommend_topn: int = 500,
) -> Dict[int, float]:
    """Return collaborative candidate scores.

    Supports two model styles:
    1) ItemKNN-style models exposing ``_similar_items``.
    2) User-level recommenders such as ALS/BPRMF exposing ``recommend(user_id, seen, k)``.

    The second path is important for KuaiRand, where ALS/BPRMF are often much
    stronger than item-neighborhood candidates on the large sparse catalog.
    """
    if cf_model is None:
        return {}
    scores: Dict[int, float] = {}

    if hasattr(cf_model, "_similar_items") and seeds:
        recent = list(reversed(seeds))
        for pos, it in enumerate(recent, start=1):
            recency_weight = 1.0 / float(pos)
            for j, s in cf_model._similar_items(int(it)):
                j = int(j)
                if j in seen:
                    continue
                if candidate_filter is not None and j not in candidate_filter:
                    continue
                scores[j] = scores.get(j, 0.0) + recency_weight * float(s)
        return scores

    if hasattr(cf_model, "recommend"):
        try:
            recs = cf_model.recommend(int(user_id), set(int(x) for x in seen), int(recommend_topn))
        except Exception:
            recs = []
        denom = max(1, len(recs))
        for rank, j in enumerate(recs):
            j = int(j)
            if j in seen:
                continue
            if candidate_filter is not None and j not in candidate_filter:
                continue
            # Monotone rank score, normalized to (0,1].
            scores[j] = max(scores.get(j, 0.0), 1.0 - (float(rank) / float(denom)))
    return scores

def _hybrid_candidate_scores(
    *,
    ann_scores: Dict[int, float],
    cf_scores: Dict[int, float],
    pop_scores: Dict[int, float],
    conflict_penalty: float,
    sparse_user: bool,
    ann_confidence: float,
    ann_conf_floor: float,
    ann_weight_sparse: float | None = None,
    cf_weight_sparse: float | None = None,
    pop_weight_sparse: float | None = None,
    ann_weight_dense: float | None = None,
    cf_weight_dense: float | None = None,
    pop_weight_dense: float | None = None,
) -> Dict[int, float]:
    """Score the original channel-support union before selecting a pool.

    Normalization domains are the complete retrieved channel dictionaries,
    never the final selected items. Missing-channel values retain the original
    sparse-retrieval zero semantics.
    """
    ann_norm = _normalize_scores(ann_scores)
    cf_norm = _normalize_scores(cf_scores)
    pop_norm = _normalize_scores(pop_scores)

    if sparse_user:
        ann_w = 0.55 if ann_weight_sparse is None else float(ann_weight_sparse)
        cf_w = 0.35 if cf_weight_sparse is None else float(cf_weight_sparse)
        pop_w = 0.10 if pop_weight_sparse is None else float(pop_weight_sparse)
    else:
        ann_w = 0.35 if ann_weight_dense is None else float(ann_weight_dense)
        cf_w = 0.55 if cf_weight_dense is None else float(cf_weight_dense)
        pop_w = 0.10 if pop_weight_dense is None else float(pop_weight_dense)
    if ann_confidence < ann_conf_floor:
        ann_w = max(0.10, ann_w - 0.15)
        cf_w = min(0.80, cf_w + 0.10)
        pop_w = min(0.20, 1.0 - ann_w - cf_w)
    s = ann_w + cf_w + pop_w
    ann_w, cf_w, pop_w = ann_w / s, cf_w / s, pop_w / s

    union = set(ann_scores) | set(cf_scores) | set(pop_scores)
    merged_scores: Dict[int, float] = {}
    for i in union:
        a = float(ann_norm.get(int(i), 0.0))
        c = float(cf_norm.get(int(i), 0.0))
        p = float(pop_norm.get(int(i), 0.0))
        merged_scores[int(i)] = ann_w * a + cf_w * c + pop_w * p - float(conflict_penalty) * abs(a - c)

    return merged_scores


def _merge_hybrid_candidates(
    *,
    seen: set[int],
    ann_scores: Dict[int, float],
    cf_scores: Dict[int, float],
    pop_scores: Dict[int, float],
    ann_quota: int,
    cf_quota: int,
    pop_quota: int,
    per_user_topN: int,
    conflict_penalty: float,
    sparse_user: bool,
    ann_confidence: float,
    ann_conf_floor: float,
    ann_weight_sparse: float | None = None,
    cf_weight_sparse: float | None = None,
    pop_weight_sparse: float | None = None,
    ann_weight_dense: float | None = None,
    cf_weight_dense: float | None = None,
    pop_weight_dense: float | None = None,
) -> tuple[List[int], Dict[str, List[float]], Dict[str, int]]:
    merged_scores = _hybrid_candidate_scores(
        ann_scores=ann_scores, cf_scores=cf_scores, pop_scores=pop_scores,
        conflict_penalty=conflict_penalty, sparse_user=sparse_user,
        ann_confidence=ann_confidence, ann_conf_floor=ann_conf_floor,
        ann_weight_sparse=ann_weight_sparse, cf_weight_sparse=cf_weight_sparse,
        pop_weight_sparse=pop_weight_sparse, ann_weight_dense=ann_weight_dense,
        cf_weight_dense=cf_weight_dense, pop_weight_dense=pop_weight_dense,
    )

    picked: List[int] = []
    picked_set: set[int] = set()
    counts = {"ann_added": 0, "cf_added": 0, "pop_added": 0, "merged_added": 0}

    def add_from(items: List[int], key: str):
        for it in items:
            if it in seen or it in picked_set:
                continue
            picked.append(int(it))
            picked_set.add(int(it))
            counts[key] += 1
            if len(picked) >= per_user_topN:
                break

    add_from(_topk_dict(ann_scores, ann_quota, seen | picked_set), "ann_added")
    if len(picked) < per_user_topN:
        add_from(_topk_dict(cf_scores, cf_quota, seen | picked_set), "cf_added")
    if len(picked) < per_user_topN:
        add_from(_topk_dict(pop_scores, pop_quota, seen | picked_set), "pop_added")
    if len(picked) < per_user_topN:
        add_from(_topk_dict(merged_scores, per_user_topN, seen | picked_set), "merged_added")

    picked = picked[:per_user_topN]
    arrays = {
        "candidate_scores": [float(merged_scores.get(int(i), 0.0)) for i in picked],
        "ann_scores": [float(ann_scores.get(int(i), 0.0)) for i in picked],
        "cf_scores": [float(cf_scores.get(int(i), 0.0)) for i in picked],
    }
    return picked, arrays, counts


def main() -> None:
    generation_started = time.monotonic()
    p = argparse.ArgumentParser(description="Generate per-user candidate pools via ANN / hybrid fusion (M3)")
    p.add_argument("--processed_dir", type=str, required=True)
    p.add_argument("--index_dir", type=str, required=True)
    p.add_argument("--mode", choices=["ann", "hybrid", "pop", "cf"], default="ann")
    p.add_argument("--cf_model_path", type=str, default=None)
    p.add_argument("--cf_backend", choices=["seed_neighbors", "recommend", "als", "bprmf", "auto"], default="seed_neighbors", help="CF candidate scoring backend. Use recommend/als for large sparse KuaiRand catalogs.")
    p.add_argument("--per_user_topN", type=int, default=200)
    p.add_argument("--per_item_neighbors", type=int, default=50)
    p.add_argument("--recent_k", type=int, default=3)
    p.add_argument("--cf_recent_k", type=int, default=10)
    p.add_argument("--exp_id", type=str, default="m3")
    p.add_argument("--log_dir", type=str, default="outputs")

    # RQ3 adaptive-hybrid controls
    p.add_argument("--hybrid_strategy", choices=["adaptive", "fixed"], default="adaptive")
    p.add_argument("--ann_conf_floor", type=float, default=0.4)
    p.add_argument("--cf_release_share", type=float, default=0.85)
    p.add_argument("--sparse_user_threshold", type=int, default=20)
    p.add_argument("--ann_quota_sparse", type=int, default=100)
    p.add_argument("--cf_quota_sparse", type=int, default=70)
    p.add_argument("--pop_quota_sparse", type=int, default=30)
    p.add_argument("--ann_quota_dense", type=int, default=60)
    p.add_argument("--cf_quota_dense", type=int, default=110)
    p.add_argument("--pop_quota_dense", type=int, default=30)
    p.add_argument("--conflict_penalty", type=float, default=0.10)
    p.add_argument("--cf_recommend_topn", type=int, default=500, help="Top-N user-level CF recs to convert into candidate scores for ALS/BPRMF-style models")
    p.add_argument("--ann_weight_sparse", type=float, default=None)
    p.add_argument("--cf_weight_sparse", type=float, default=None)
    p.add_argument("--pop_weight_sparse", type=float, default=None)
    p.add_argument("--ann_weight_dense", type=float, default=None)
    p.add_argument("--cf_weight_dense", type=float, default=None)
    p.add_argument("--pop_weight_dense", type=float, default=None)
    # Reproducibility/config-guard metadata. These let the Kaggle resume
    # notebook detect stale candidates that were generated by an older preset.
    p.add_argument("--variant_name", type=str, default="")
    p.add_argument("--preset_name", type=str, default="")
    p.add_argument("--dataset_profile", type=str, default="")
    p.add_argument("--candidate_config_hash", type=str, default="")
    p.add_argument("--candidate_config_json", type=str, default="")
    p.add_argument("--retrieval_only_reference_candidates", type=str, default=None)
    p.add_argument("--retrieval_only_reference_meta", type=str, default=None)
    p.add_argument("--retrieval_only_ann_source_candidates", type=str, default=None)
    p.add_argument("--retrieval_only_ann_source_meta", type=str, default=None)
    args = p.parse_args()

    if any((args.retrieval_only_reference_candidates, args.retrieval_only_reference_meta,
            args.retrieval_only_ann_source_candidates, args.retrieval_only_ann_source_meta)):
        from rga.entrypoints.candidate_source_reference import generate_retrieval_only
        generate_retrieval_only(args)
        return

    proc = Path(args.processed_dir)
    users, items, inter, train, val, test = load_processed(args.processed_dir)
    histories = build_user_histories(train)
    seen = seen_items_from_train(train)
    pop = popularity_from_train(train).to_dict()
    pop_ranked = [int(i) for i, _ in sorted(pop.items(), key=lambda x: (-x[1], x[0]))]
    max_pop = max(pop.values()) if pop else 1.0

    cf_model = _load_cf_model(args.cf_model_path) if args.mode in {"hybrid", "cf"} else None

    index_dir = Path(args.index_dir)
    idx = None
    embs = None
    itemid_to_row: Dict[int, int] = {}
    row_to_itemid = np.array([], dtype=int)
    if args.mode in {"ann", "hybrid"}:
        idx, _ = _load_index(index_dir)
        embs = np.load(index_dir / "embeddings.npy")
        items_df = pd.read_csv(proc / "items.csv").sort_values("item_id").reset_index(drop=True)
        if embs.shape[0] != len(items_df):
            raise RuntimeError("embeddings.npy row count does not match items.csv row count. Check build pipeline.")
        item_ids = items_df["item_id"].astype(int).tolist()
        itemid_to_row = {it: ridx for ridx, it in enumerate(item_ids)}
        row_to_itemid = np.array(item_ids, dtype=int)

    out_dir = Path(args.log_dir) / args.exp_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "candidates.jsonl"

    meta_acc = {
        "ann_added": 0,
        "cf_added": 0,
        "pop_added": 0,
        "merged_added": 0,
        "ann_conf_sum": 0.0,
        "eff_ann_quota_sum": 0.0,
        "eff_cf_quota_sum": 0.0,
        "eff_pop_quota_sum": 0.0,
    }

    n_users = 0
    with out_path.open("w", encoding="utf-8") as fw:
        for u in users["user_id"].tolist():
            u = int(u)
            user_seen = seen.get(u, set())
            hist = histories.get(u, [])
            hist_len = len(hist)
            sparse_user = hist_len < int(args.sparse_user_threshold)

            pop_scores = {int(i): float(pop.get(int(i), 0)) / max_pop for i in pop_ranked[: max(args.per_user_topN * 3, 500)]}

            if args.mode == "pop":
                picked = [i for i in pop_ranked if i not in user_seen][: args.per_user_topN]
                rec = {"user_id": u, "candidates": [int(x) for x in picked], "ann_confidence": 0.0, "history_len": hist_len}
                fw.write(json.dumps(rec) + "\n")
                n_users += 1
                continue

            if args.mode == "cf":
                cf_seeds = list(hist[-args.cf_recent_k :]) if hist else []
                cf_scores = _cf_seed_scores(cf_model, u, cf_seeds, user_seen, recommend_topn=max(args.cf_recommend_topn, args.per_user_topN * 3))
                cf_norm = _normalize_scores(cf_scores)
                picked = _topk_dict(cf_scores, args.per_user_topN, user_seen)
                picked_set = set(picked)
                if len(picked) < args.per_user_topN:
                    for item_id in pop_ranked:
                        item_id = int(item_id)
                        if item_id in user_seen or item_id in picked_set:
                            continue
                        picked.append(item_id)
                        picked_set.add(item_id)
                        if len(picked) >= args.per_user_topN:
                            break
                picked = picked[: args.per_user_topN]
                rec = {
                    "user_id": u,
                    "candidates": [int(x) for x in picked],
                    "candidate_scores": [float(cf_norm.get(int(x), 0.0)) for x in picked],
                    "ann_scores": [0.0 for _ in picked],
                    "cf_scores": [float(cf_scores.get(int(x), 0.0)) for x in picked],
                    "ann_confidence": 0.0,
                    "history_len": hist_len,
                }
                fw.write(json.dumps(rec) + "\n")
                n_users += 1
                meta_acc["cf_added"] += len([x for x in picked if float(cf_scores.get(int(x), 0.0)) > 0.0])
                meta_acc["pop_added"] += len([x for x in picked if float(cf_scores.get(int(x), 0.0)) <= 0.0])
                meta_acc["eff_cf_quota_sum"] += float(args.per_user_topN)
                continue

            ann_seeds = list(hist[-args.recent_k :]) if hist else []
            ann_scores, ann_conf = _ann_seed_scores(
                index=idx,
                embs=embs,
                itemid_to_row=itemid_to_row,
                row_to_itemid=row_to_itemid,
                seeds=ann_seeds,
                per_item_neighbors=args.per_item_neighbors,
            )
            ann_scores = {i: s for i, s in ann_scores.items() if i not in user_seen}

            if args.mode == "ann":
                ranked_ann = _topk_dict(ann_scores, args.per_user_topN, user_seen)
                if len(ranked_ann) < args.per_user_topN:
                    backfill = [i for i in pop_ranked if i not in user_seen and i not in set(ranked_ann)]
                    ranked_ann = (ranked_ann + backfill)[: args.per_user_topN]
                ann_arr = [float(ann_scores.get(int(i), 0.0)) for i in ranked_ann]
                rec = {
                    "user_id": u,
                    "candidates": [int(x) for x in ranked_ann],
                    "candidate_scores": ann_arr,
                    "ann_scores": ann_arr,
                    "cf_scores": [0.0 for _ in ranked_ann],
                    "ann_confidence": float(ann_conf),
                    "history_len": hist_len,
                }
                fw.write(json.dumps(rec) + "\n")
                n_users += 1
                continue

            # Hybrid mode
            cf_seeds = list(hist[-args.cf_recent_k :]) if hist else []
            cf_scores = _cf_seed_scores(cf_model, u, cf_seeds, user_seen, recommend_topn=max(args.cf_recommend_topn, args.per_user_topN * 3))

            if sparse_user:
                ann_quota = int(args.ann_quota_sparse)
                cf_quota = int(args.cf_quota_sparse)
                pop_quota = int(args.pop_quota_sparse)
            else:
                ann_quota = int(args.ann_quota_dense)
                cf_quota = int(args.cf_quota_dense)
                pop_quota = int(args.pop_quota_dense)

            if args.hybrid_strategy == "adaptive":
                if ann_conf < float(args.ann_conf_floor) or not ann_scores:
                    release_all = ann_quota if not ann_scores else int(round(ann_quota * max(0.0, args.ann_conf_floor - ann_conf) / max(args.ann_conf_floor, 1e-6)))
                    ann_quota = max(0, ann_quota - release_all)
                    cf_gain = int(round(release_all * float(args.cf_release_share)))
                    cf_quota += cf_gain
                    pop_quota += max(0, release_all - cf_gain)

            picked, arrays, counts = _merge_hybrid_candidates(
                seen=user_seen,
                ann_scores=ann_scores,
                cf_scores=cf_scores,
                pop_scores=pop_scores,
                ann_quota=ann_quota,
                cf_quota=cf_quota,
                pop_quota=pop_quota,
                per_user_topN=args.per_user_topN,
                conflict_penalty=args.conflict_penalty,
                sparse_user=sparse_user,
                ann_confidence=ann_conf,
                ann_conf_floor=args.ann_conf_floor,
                ann_weight_sparse=args.ann_weight_sparse,
                cf_weight_sparse=args.cf_weight_sparse,
                pop_weight_sparse=args.pop_weight_sparse,
                ann_weight_dense=args.ann_weight_dense,
                cf_weight_dense=args.cf_weight_dense,
                pop_weight_dense=args.pop_weight_dense,
            )

            rec = {
                "user_id": u,
                "candidates": [int(x) for x in picked],
                **arrays,
                "ann_confidence": float(ann_conf),
                "history_len": hist_len,
            }
            fw.write(json.dumps(rec) + "\n")
            n_users += 1

            meta_acc["ann_added"] += counts["ann_added"]
            meta_acc["cf_added"] += counts["cf_added"]
            meta_acc["pop_added"] += counts["pop_added"]
            meta_acc["merged_added"] += counts["merged_added"]
            meta_acc["ann_conf_sum"] += float(ann_conf)
            meta_acc["eff_ann_quota_sum"] += float(ann_quota)
            meta_acc["eff_cf_quota_sum"] += float(cf_quota)
            meta_acc["eff_pop_quota_sum"] += float(pop_quota)

    try:
        expected_candidate_config = json.loads(args.candidate_config_json) if args.candidate_config_json else {}
    except Exception:
        expected_candidate_config = {"parse_error": True, "raw": args.candidate_config_json[:1000]}

    cf_model_name = None
    if args.cf_model_path:
        name = Path(args.cf_model_path).name.lower()
        if "bpr" in name:
            cf_model_name = "bprmf"
        elif "als" in name:
            cf_model_name = "als"
        elif "itemknn" in name or "item_knn" in name:
            cf_model_name = "itemknn"

    meta_out = {
        "schema_version": "rq23_config_guard_v8",
        "variant": args.variant_name or None,
        "rq23_preset": args.preset_name or None,
        "dataset_profile": args.dataset_profile or None,
        "candidate_config_hash": args.candidate_config_hash or None,
        "expected_candidate_config": expected_candidate_config,
        "processed_dir": str(proc),
        "index_dir": str(index_dir),
        "mode": args.mode,
        "hybrid_strategy": args.hybrid_strategy if args.mode == "hybrid" else None,
        "ann_conf_floor": args.ann_conf_floor if args.mode == "hybrid" else None,
        "cf_release_share": args.cf_release_share if args.mode == "hybrid" else None,
        "cf_recommend_topn": args.cf_recommend_topn if args.mode in {"hybrid", "cf"} else None,
        "cf_model": cf_model_name if args.mode in {"hybrid", "cf"} else None,
        "cf_model_path": args.cf_model_path if args.mode in {"hybrid", "cf"} else None,
        "cf_backend": args.cf_backend if args.mode in {"hybrid", "cf"} else None,
        "per_user_topN": args.per_user_topN,
        "per_item_neighbors": args.per_item_neighbors,
        "recent_k": args.recent_k,
        "cf_recent_k": args.cf_recent_k if args.mode in {"hybrid", "cf"} else None,
        "sparse_user_threshold": args.sparse_user_threshold if args.mode == "hybrid" else None,
        "ann_quota_sparse": args.ann_quota_sparse if args.mode == "hybrid" else None,
        "cf_quota_sparse": args.cf_quota_sparse if args.mode == "hybrid" else None,
        "pop_quota_sparse": args.pop_quota_sparse if args.mode == "hybrid" else None,
        "ann_quota_dense": args.ann_quota_dense if args.mode == "hybrid" else None,
        "cf_quota_dense": args.cf_quota_dense if args.mode == "hybrid" else None,
        "pop_quota_dense": args.pop_quota_dense if args.mode == "hybrid" else None,
        "conflict_penalty": args.conflict_penalty if args.mode == "hybrid" else None,
        "ann_weight_sparse": args.ann_weight_sparse if args.mode == "hybrid" else None,
        "cf_weight_sparse": args.cf_weight_sparse if args.mode == "hybrid" else None,
        "pop_weight_sparse": args.pop_weight_sparse if args.mode == "hybrid" else None,
        "ann_weight_dense": args.ann_weight_dense if args.mode == "hybrid" else None,
        "cf_weight_dense": args.cf_weight_dense if args.mode == "hybrid" else None,
        "pop_weight_dense": args.pop_weight_dense if args.mode == "hybrid" else None,
        "n_users": n_users,
        "timestamp": int(time.time()),
        "generation_seconds": float(time.monotonic() - generation_started),
    }
    if args.mode in {"hybrid", "cf"} and n_users > 0:
        meta_out.update(
            {
                "ann_added": int(meta_acc["ann_added"]),
                "cf_added": int(meta_acc["cf_added"]),
                "pop_added": int(meta_acc["pop_added"]),
                "merged_added": int(meta_acc["merged_added"]),
                "avg_ann_confidence": float(meta_acc["ann_conf_sum"] / n_users),
                "avg_effective_ann_quota": float(meta_acc["eff_ann_quota_sum"] / n_users),
                "avg_effective_cf_quota": float(meta_acc["eff_cf_quota_sum"] / n_users),
                "avg_effective_pop_quota": float(meta_acc["eff_pop_quota_sum"] / n_users),
            }
        )
    (out_dir / "candidates_meta.json").write_text(json.dumps(meta_out, indent=2))
    print(f"[M3] wrote candidates for {n_users} users -> {out_path}")


if __name__ == "__main__":
    main()
