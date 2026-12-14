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


def _candidate_diagnostics(*, user_id: int, candidates: List[int], ranked: List[int], seen: set[int], model: Any, candidate_context: Dict[str, Any]) -> Dict[str, float]:
    eligible = [int(i) for i in candidates if int(i) not in seen]
    q = getattr(model, "Q", {}) or {}
    ann_scores = candidate_context.get("ann_scores") or {}
    merged_scores = candidate_context.get("candidate_scores") or {}
    cf_scores = candidate_context.get("cf_scores") or {}

    def has_q(i: int) -> float:
        return 1.0 if (int(user_id), int(i)) in q else 0.0

    def q_source(i: int) -> str:
        fn = getattr(model, "q_score_source", None)
        return str(fn(int(user_id), int(i))) if callable(fn) else ("direct" if has_q(i) else "prior")

    def has_pos(d: Dict[int, float], i: int) -> float:
        return 1.0 if float(d.get(int(i), 0.0)) > 0.0 else 0.0

    top = [int(i) for i in ranked]
    q_cov = float(np.mean([has_q(i) for i in eligible])) if eligible else float("nan")
    top_q_cov = float(np.mean([has_q(i) for i in top])) if top else float("nan")
    factorized_cov = float(np.mean([q_source(i) == "factorized" for i in eligible])) if eligible else float("nan")
    top_factorized_cov = float(np.mean([q_source(i) == "factorized" for i in top])) if top else float("nan")
    learned_cov = float(np.mean([q_source(i) in {"direct", "factorized"} for i in eligible])) if eligible else float("nan")
    top_learned_cov = float(np.mean([q_source(i) in {"direct", "factorized"} for i in top])) if top else float("nan")
    ann_share = float(np.mean([has_pos(ann_scores, i) for i in eligible])) if eligible and ann_scores else 0.0
    top_ann_share = float(np.mean([has_pos(ann_scores, i) for i in top])) if top and ann_scores else 0.0
    merged_share = float(np.mean([has_pos(merged_scores, i) for i in eligible])) if eligible and merged_scores else 0.0
    top_merged_share = float(np.mean([has_pos(merged_scores, i) for i in top])) if top and merged_scores else 0.0
    cf_share = float(np.mean([has_pos(cf_scores, i) for i in eligible])) if eligible and cf_scores else 0.0
    top_cf_share = float(np.mean([has_pos(cf_scores, i) for i in top])) if top and cf_scores else 0.0
    return {
        "candidate_pool_size": float(len(eligible)),
        "candidate_q_coverage": learned_cov,
        "topk_q_coverage": top_learned_cov,
        "candidate_fallback_rate": float(1.0 - learned_cov) if not pd.isna(learned_cov) else float("nan"),
        "topk_fallback_rate": float(1.0 - top_learned_cov) if not pd.isna(top_learned_cov) else float("nan"),
        # Explicit names for paper reporting. The legacy keys above are kept
        # for compatibility; these rates concern direct tabular-Q coverage,
        # not M3 candidate-generation fallback.
        "candidate_direct_q_coverage": q_cov,
        "topk_direct_q_coverage": top_q_cov,
        "candidate_factorized_q_coverage": factorized_cov,
        "topk_factorized_q_coverage": top_factorized_cov,
        "candidate_learned_q_coverage": learned_cov,
        "topk_learned_q_coverage": top_learned_cov,
        "candidate_q_fallback_rate": float(1.0 - learned_cov) if not pd.isna(learned_cov) else float("nan"),
        "topk_q_fallback_rate": float(1.0 - top_learned_cov) if not pd.isna(top_learned_cov) else float("nan"),
        "candidate_ann_positive_rate": ann_share,
        "topk_ann_positive_rate": top_ann_share,
        "candidate_merged_positive_rate": merged_share,
        "topk_merged_positive_rate": top_merged_share,
        "candidate_cf_positive_rate": cf_share,
        "topk_cf_positive_rate": top_cf_share,
    }


def main() -> None:
    evaluation_started = time.monotonic()
    p = argparse.ArgumentParser(description="Evaluate bandit/ranker with per-user + CI")
    p.add_argument("--processed_dir", type=str, required=True)
    p.add_argument("--candidates_path", type=str, required=True)
    p.add_argument("--model_path", type=str, required=True)
    p.add_argument(
        "--algo",
        choices=[
            "epsgreedy",
            "behavior_cloning",
            "ucb",
            "thompson",
            "iql_tabular",
            "iql_safety_constrained",
            "iql_prior_ablation",
        ],
        required=True,
    )
    p.add_argument("--exp_id", type=str, default="m4")
    p.add_argument("--log_dir", type=str, default="outputs")
    p.add_argument("--k_list", type=int, nargs="+", default=[5, 10])
    p.add_argument("--dump_per_user", action="store_true", default=True)
    p.add_argument("--n_boot", type=int, default=1000)
    p.add_argument("--training_seed", type=int, default=42)
    p.add_argument("--bootstrap_seed", type=int, default=42)
    p.add_argument("--index_dir", type=str, default=None, help="Optional embeddings dir for semantic coherence/ILD")
    args = p.parse_args()

    with open(args.model_path, "rb") as f:
        model = pickle.load(f)
    if args.algo == "iql_prior_ablation":
        # Same fitted Q model and fusion weights; only the learned low-rank
        # completion is disabled so this is a clean fallback-prior ablation.
        model.q_generalizer_enabled = False

    users, items, inter, train, val, test = load_processed(args.processed_dir)
    seen = seen_items_from_train(train)
    pop = popularity_from_train(train).to_dict()
    cands = _read_candidates(Path(args.candidates_path))
    positives = {int(u): set(int(i) for i in g["item_id"].tolist()) for u, g in test.groupby("user_id")}
    kmax = max(args.k_list)
    emb_map = load_embedding_map(args.index_dir, args.processed_dir)
    feat_map = item_feature_sets(args.processed_dir)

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
        candidate_context = {
            "candidate_scores": cand_rec.get("candidate_scores", {}) or {},
            "ann_scores": cand_rec.get("ann_scores", {}) or {},
            "cf_scores": cand_rec.get("cf_scores", {}) or {},
            "pop_scores": {int(i): float(pop.get(int(i), 0)) for i in cand},
            "ann_confidence": float(cand_rec.get("ann_confidence", 0.0)),
            "history_len": int(cand_rec.get("history_len", 0)),
        }
        conflict_reference = get_conflict_reference_scores(cand_rec, cand)
        if conflict_reference is not None:
            candidate_context["conflict_reference_scores"] = conflict_reference
        try:
            ranked = model.rank_from_candidates(int(u), cand, sset, kmax, candidate_context=candidate_context)
        except TypeError:
            ranked = model.rank_from_candidates(int(u), cand, sset, kmax)
        ranked = [int(i) for i in ranked[:kmax]]
        recs_per_user[int(u)] = ranked

        final_scores = None
        gate_mix_weight = float("nan")
        if hasattr(model, "score_candidates_with_gate"):
            try:
                final_scores, gate_mix_weight = model.score_candidates_with_gate(
                    int(u), cand, sset, candidate_context=candidate_context
                )
            except TypeError:
                final_scores = None
        elif hasattr(model, "score_candidates"):
            try:
                final_scores = model.score_candidates(int(u), cand, sset, candidate_context=candidate_context)
            except TypeError:
                final_scores = None
        user_vec = user_profile_embedding(int(u), sset, emb_map)
        profile_sem = semantic_scores_to_user(ranked, user_vec, emb_map)
        sem_for_conflict = (
            conflict_reference if conflict_reference is not None
            else (candidate_context.get("ann_scores") or profile_sem)
        )
        avg_conflict, high_conflict = semantic_conflict(ranked, final_scores, sem_for_conflict)
        diag = _candidate_diagnostics(user_id=int(u), candidates=cand, ranked=ranked, seen=sset, model=model, candidate_context=candidate_context)
        extras[int(u)] = {
            "semantic_coherence": semantic_coherence(ranked, emb_map),
            "embedding_ild": embedding_ild(ranked, emb_map),
            "category_ild": category_ild(ranked, feat_map),
            "avg_conflict": avg_conflict,
            "high_conflict_rate": high_conflict,
            "iql_gate_mix_weight": gate_mix_weight,
            "iql_gate_active": float(gate_mix_weight > 0.0) if np.isfinite(gate_mix_weight) else float("nan"),
            **diag,
        }

    metrics = aggregate_at_ks(recs_per_user, positives, args.k_list, pop)
    metrics["catalog_coverage"] = catalog_coverage(recs_per_user, int(len(items)))
    diag_keys = [
        "semantic_coherence", "embedding_ild", "category_ild", "avg_conflict", "high_conflict_rate",
        "iql_gate_mix_weight", "iql_gate_active",
        "candidate_pool_size", "candidate_q_coverage", "topk_q_coverage",
        "candidate_fallback_rate", "topk_fallback_rate",
        "candidate_direct_q_coverage", "topk_direct_q_coverage",
        "candidate_factorized_q_coverage", "topk_factorized_q_coverage",
        "candidate_learned_q_coverage", "topk_learned_q_coverage",
        "candidate_q_fallback_rate", "topk_q_fallback_rate",
        "candidate_ann_positive_rate", "topk_ann_positive_rate",
        "candidate_merged_positive_rate", "topk_merged_positive_rate",
        "candidate_cf_positive_rate", "topk_cf_positive_rate",
    ]
    for key in diag_keys:
        metrics[key] = _safe_mean([v.get(key, np.nan) for v in extras.values()])
    metrics["model_q_pair_count"] = int(len(getattr(model, "Q", {}) or {}))
    metrics["model_global_reward_mean"] = float(getattr(model, "global_reward_mean", np.nan))
    metrics["model_q_generalizer"] = str(getattr(model, "q_generalizer", "none"))
    metrics["model_q_generalizer_enabled"] = bool(getattr(model, "q_generalizer_enabled", False))
    metrics["model_generalizer_rank"] = int(getattr(model, "generalizer_rank", 0) or 0)
    metrics["model_generalizer_train_rmse"] = float(getattr(model, "generalizer_train_rmse", np.nan))
    metrics["model_iql_mix_weight"] = float(getattr(model, "iql_mix_weight", np.nan))

    out_dir = Path(args.log_dir) / args.exp_id / "bandit" / args.algo
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        **metrics,
        "timestamp": int(time.time()),
        "n_users_eval": int(len(positives)),
        "n_items_catalog": int(len(items)),
        "training_seed": int(args.training_seed),
        "bootstrap_seed": int(args.bootstrap_seed),
        "diagnostics_version": "seeded_statistics_v2",
        "evaluation_seconds": float(time.monotonic() - evaluation_started),
    }
    (out_dir / "metrics.json").write_text(json.dumps(payload, indent=2))

    if args.dump_per_user:
        dfu = per_user_metrics(recs_per_user, positives, args.k_list, pop)
        for key in diag_keys:
            dfu[key] = dfu["user_id"].map(lambda u: extras.get(int(u), {}).get(key, np.nan))
        dfu = add_user_strata_columns(dfu, build_user_strata_features(train, positives, pop))
        dfu["training_seed"] = int(args.training_seed)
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
