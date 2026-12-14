from __future__ import annotations

import argparse
import json
import pickle
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from rga.data.processed import load_processed, seen_items_from_train, popularity_from_train
from rga.eval.metrics import aggregate_at_ks
from rga.eval.per_user import per_user_metrics
from rga.eval.strata import add_user_strata_columns, build_user_strata_features
from rga.eval.conflict_reference import parse_conflict_reference_scores, get_conflict_reference_scores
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


def _read_candidates(path: Path) -> Dict[int, Dict[str, Any]]:
    out: Dict[int, Dict[str, Any]] = {}
    with path.open() as f:
        for line in f:
            obj = json.loads(line)
            items = [int(x) for x in obj["candidates"]]
            rec: Dict[str, Any] = {"items": items, "ann_confidence": float(obj.get("ann_confidence", 0.0)), "history_len": int(obj.get("history_len", 0))}
            for key in ("candidate_scores", "ann_scores", "cf_scores"):
                vals = obj.get(key)
                if isinstance(vals, list) and len(vals) == len(items):
                    rec[key] = {int(i): float(v) for i, v in zip(items, vals)}
            conflict_reference = parse_conflict_reference_scores(obj, items)
            if conflict_reference is not None:
                rec["conflict_reference_scores"] = conflict_reference
            out[int(obj["user_id"])] = rec
    return out


def _safe_mean(vals: List[float]) -> float:
    vals = [float(v) for v in vals if np.isfinite(v)]
    return float(np.mean(vals)) if vals else float("nan")


def _normalize(values: Dict[int, float]) -> Dict[int, float]:
    if not values:
        return {}
    arr = np.asarray(list(values.values()), dtype=float)
    mx = float(np.nanmax(arr)); mn = float(np.nanmin(arr)); rng = mx - mn
    if not np.isfinite(mx) or not np.isfinite(mn) or rng <= 1e-9:
        return {int(k): 0.0 for k in values.keys()}
    return {int(k): float((float(v) - mn) / rng) for k, v in values.items()}


def main() -> None:
    p = argparse.ArgumentParser(description="E2E eval (candidates -> ranker) with per-user + CI")
    p.add_argument("--processed_dir", type=str, required=True)
    p.add_argument("--candidates_path", type=str, required=True)
    p.add_argument("--ranker", choices=["passthrough", "hybrid", "pop", "itemknn"], default="hybrid")
    p.add_argument("--model_path", type=str, default=None)
    p.add_argument("--exp_id", type=str, default="m3")
    p.add_argument("--log_dir", type=str, default="outputs")
    p.add_argument("--k_list", type=int, nargs="+", default=[5, 10])
    p.add_argument("--dump_per_user", action="store_true", default=True)
    p.add_argument("--n_boot", type=int, default=1000)
    p.add_argument("--evaluation_seed", type=int, default=42)
    p.add_argument("--bootstrap_seed", type=int, default=42)
    p.add_argument("--index_dir", type=str, default=None)
    args = p.parse_args()

    users, items, inter, train, val, test = load_processed(args.processed_dir)
    seen = seen_items_from_train(train)
    pop = popularity_from_train(train).to_dict()
    cands = _read_candidates(Path(args.candidates_path))
    positives = {int(u): set(int(i) for i in g["item_id"].tolist()) for u, g in test.groupby("user_id")}
    kmax = max(args.k_list)
    emb_map = load_embedding_map(args.index_dir, args.processed_dir)
    feat_map = item_feature_sets(args.processed_dir)

    knn = None
    if args.ranker == "itemknn":
        if not args.model_path:
            raise ValueError("--model_path required for itemknn reranker")
        with open(args.model_path, "rb") as f:
            knn = pickle.load(f)

    recs_per_user: Dict[int, List[int]] = {}
    extras: Dict[int, Dict[str, float]] = {}

    for u in positives.keys():
        cand_rec = cands.get(int(u), {"items": []})
        cand = [int(i) for i in cand_rec.get("items", [])]
        if not cand:
            recs_per_user[int(u)] = []
            extras[int(u)] = {}
            continue
        sset = seen.get(int(u), set())
        ann_scores = cand_rec.get("ann_scores", {}) or {}
        merged_scores = cand_rec.get("candidate_scores", {}) or {}
        cand = [i for i in cand if i not in sset]

        if args.ranker == "passthrough":
            ranked = list(cand)
            final_scores = {int(i): float(len(cand) - r) for r, i in enumerate(ranked)}
        elif args.ranker == "hybrid":
            if merged_scores:
                ranked = [i for i, _ in sorted(((i, merged_scores.get(i, 0.0)) for i in cand), key=lambda x: (-x[1], x[0]))]
                final_scores = {int(i): float(merged_scores.get(i, 0.0)) for i in ranked}
            else:
                ranked = list(cand)
                final_scores = {int(i): float(len(cand) - r) for r, i in enumerate(ranked)}
        elif args.ranker == "pop":
            ranked = sorted(cand, key=lambda i: (-pop.get(i, 0), i))
            final_scores = {int(i): float(pop.get(int(i), 0)) for i in ranked}
        else:
            scores: Dict[int, float] = {}
            cand_set = set(cand)
            for it in sset:
                for j, s in knn._similar_items(it):
                    if j in sset or j not in cand_set:
                        continue
                    scores[j] = scores.get(j, 0.0) + float(s)
            ranked = [i for i, _ in sorted(scores.items(), key=lambda x: (-x[1], x[0]))]
            ranked += [i for i in cand if i not in set(ranked)]
            final_scores = scores

        ranked = ranked[:kmax]
        recs_per_user[int(u)] = ranked
        user_vec = user_profile_embedding(int(u), sset, emb_map)
        profile_sem = semantic_scores_to_user(ranked, user_vec, emb_map)
        conflict_reference = get_conflict_reference_scores(cand_rec, cand)
        sem_for_conflict = (
            conflict_reference if conflict_reference is not None
            else (ann_scores if ann_scores else profile_sem)
        )
        avg_conflict, high_conflict = semantic_conflict(ranked, final_scores, sem_for_conflict)
        extras[int(u)] = {
            "semantic_coherence": semantic_coherence(ranked, emb_map),
            "embedding_ild": embedding_ild(ranked, emb_map),
            "category_ild": category_ild(ranked, feat_map),
            "avg_conflict": avg_conflict,
            "high_conflict_rate": high_conflict,
        }

    metrics = aggregate_at_ks(recs_per_user, positives, args.k_list, pop)
    metrics["catalog_coverage"] = catalog_coverage(recs_per_user, int(len(items)))
    for key in ["semantic_coherence", "embedding_ild", "category_ild", "avg_conflict", "high_conflict_rate"]:
        metrics[key] = _safe_mean([v.get(key, np.nan) for v in extras.values()])

    out_dir = Path(args.log_dir) / args.exp_id / "e2e"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        **metrics,
        "timestamp": int(time.time()),
        "n_users_eval": int(len(positives)),
        "n_items_catalog": int(len(items)),
        "evaluation_seed": int(args.evaluation_seed),
        "bootstrap_seed": int(args.bootstrap_seed),
        "diagnostics_version": "seeded_statistics_v1",
    }
    (out_dir / "metrics.json").write_text(json.dumps(payload, indent=2))

    if args.dump_per_user:
        dfu = per_user_metrics(recs_per_user, positives, args.k_list, pop)
        for key in ["semantic_coherence", "embedding_ild", "category_ild", "avg_conflict", "high_conflict_rate"]:
            dfu[key] = dfu["user_id"].map(lambda u: extras.get(int(u), {}).get(key, np.nan))
        dfu = add_user_strata_columns(dfu, build_user_strata_features(train, positives, pop))
        dfu["evaluation_seed"] = int(args.evaluation_seed)
        dfu["top_items"] = dfu["user_id"].map(lambda u: json.dumps([int(i) for i in recs_per_user.get(int(u), [])[:kmax]]))
        per_user_path = out_dir / "per_user_metrics.csv"
        dfu.to_csv(per_user_path, index=False)
        subprocess.run([
            sys.executable, "tools/bootstrap_ci.py",
            "--per_user_csv", str(per_user_path),
            "--out_json", str(out_dir / "ci_95.json"),
            "--n_boot", str(args.n_boot),
            "--seed", str(args.bootstrap_seed),
            "--n_items", str(int(len(items))),
        ], check=True)

    print(f"[OK] wrote -> {out_dir}")


if __name__ == "__main__":
    main()
