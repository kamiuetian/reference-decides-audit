from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Dict, List, Any

import numpy as np

from rga.ope.estimators import ips, snips, doubly_robust
from rga.data.processed import load_processed, seen_items_from_train, popularity_from_train
from rga.models.baselines.itemknn import ItemKNNRecommender
from rga.models.ranker_iql.tabular_iql import TabularIQL
from rga.utils.run import record_run
from rga.eval.conflict_reference import parse_conflict_reference_scores, get_conflict_reference_scores


def _read_candidates(path: Path) -> Dict[int, Dict[str, Any]]:
    out: Dict[int, Dict[str, Any]] = {}
    with path.open() as f:
        for line in f:
            obj = json.loads(line)
            items = [int(x) for x in obj["candidates"]]
            rec: Dict[str, Any] = {
                "items": items,
                "ann_confidence": float(obj.get("ann_confidence", 0.0)),
                "history_len": int(obj.get("history_len", 0)),
            }
            for key in ("candidate_scores", "ann_scores", "cf_scores"):
                vals = obj.get(key)
                if isinstance(vals, list) and len(vals) == len(items):
                    rec[key] = {int(i): float(v) for i, v in zip(items, vals)}
            conflict_reference = parse_conflict_reference_scores(obj, items)
            if conflict_reference is not None:
                rec["conflict_reference_scores"] = conflict_reference
            out[int(obj["user_id"])] = rec
    return out


def _normalize_dict(d: Dict[int, float]) -> Dict[int, float]:
    if not d:
        return {}
    vals = list(d.values())
    mx, mn = max(vals), min(vals)
    rng = (mx - mn) if (mx - mn) > 1e-9 else 1.0
    return {int(k): float((v - mn) / rng) for k, v in d.items()}


def _softmax_from_scores(scores: Dict[int, float], temperature: float = 1.0) -> Dict[int, float]:
    if not scores:
        return {}
    sc = _normalize_dict(scores)
    arr_i = list(sc.keys())
    arr_s = np.array([sc[i] for i in arr_i], dtype=float) / max(1e-9, temperature)
    arr_s -= arr_s.max()
    exps = np.exp(arr_s)
    probs = exps / np.sum(exps)
    return {int(i): float(p) for i, p in zip(arr_i, probs)}


def _candidate_context(cand_rec: Dict[str, Any], pop: Dict[int, int]) -> Dict[str, Any]:
    items = cand_rec.get("items", [])
    context = {
        "candidate_scores": cand_rec.get("candidate_scores", {}),
        "ann_scores": cand_rec.get("ann_scores", {}),
        "cf_scores": cand_rec.get("cf_scores", {}),
        "pop_scores": {int(i): float(pop.get(int(i), 0)) for i in items},
        "ann_confidence": float(cand_rec.get("ann_confidence", 0.0)),
        "history_len": int(cand_rec.get("history_len", 0)),
    }
    conflict_reference = get_conflict_reference_scores(cand_rec, items)
    if conflict_reference is not None:
        context["conflict_reference_scores"] = conflict_reference
    return context


def _target_policy_probs(target: str,
                         user_id: int,
                         cand_rec: Dict[str, Any],
                         seen: Dict[int, set],
                         pop: Dict[int, int],
                         itemknn: ItemKNNRecommender | None,
                         iql: TabularIQL | None,
                         temperature: float,
                         epsilon: float) -> Dict[int, float]:
    sset = seen.get(int(user_id), set())
    candidates = [int(i) for i in cand_rec.get("items", [])]
    cand = [i for i in candidates if i not in sset]
    if not cand:
        return {}
    if target == "softmax-pop":
        scores = {i: float(pop.get(i, 0)) for i in cand}
        return _softmax_from_scores(scores, temperature=temperature)
    elif target == "softmax-itemknn" and itemknn is not None:
        scores: Dict[int, float] = {}
        for it in list(sset)[:50]:
            for j, s in itemknn._similar_items(it):
                if j in sset or j not in cand:
                    continue
                scores[j] = scores.get(j, 0.0) + float(s)
        if not scores:
            scores = {i: float(itemknn.item_pop.get(i, 0)) for i in cand}
        return _softmax_from_scores(scores, temperature=temperature)
    elif target == "softmax-iql" and iql is not None:
        ctx = _candidate_context(cand_rec, pop)
        if hasattr(iql, "score_candidates"):
            scores = iql.score_candidates(int(user_id), cand, sset, candidate_context=ctx)
        else:
            scores = {i: float(iql.Q.get((int(user_id), int(i)), 0.0)) for i in cand}
        return _softmax_from_scores(scores, temperature=temperature)
    elif target == "epsgreedy-pop":
        scores = {i: float(pop.get(i, 0)) for i in cand}
        if not scores:
            return {}
        top1 = sorted(scores.items(), key=lambda x: (-x[1], x[0]))[0][0]
        c = len(scores)
        uniform = {i: 1.0 / c for i in scores.keys()}
        return {i: (1.0 - epsilon) * (1.0 if i == top1 else 0.0) + epsilon * uniform[i] for i in scores.keys()}
    else:
        return {}


def _q_baseline(qsource: str,
                user_id: int,
                cand_rec: Dict[str, Any],
                seen: Dict[int, set],
                pop: Dict[int, int],
                itemknn: ItemKNNRecommender | None,
                iql: TabularIQL | None) -> Dict[int, float]:
    sset = seen.get(int(user_id), set())
    candidates = [int(i) for i in cand_rec.get("items", [])]
    cand = [i for i in candidates if i not in sset]
    if not cand:
        return {}
    if qsource == "pop":
        scores = {i: float(pop.get(i, 0)) for i in cand}
        return _normalize_dict(scores)
    elif qsource == "itemknn" and itemknn is not None:
        scores: Dict[int, float] = {}
        for it in list(sset)[:50]:
            for j, s in itemknn._similar_items(it):
                if j in sset or j not in cand:
                    continue
                scores[j] = scores.get(j, 0.0) + float(s)
        if not scores:
            scores = {i: float(itemknn.item_pop.get(i, 0)) for i in cand}
        return _normalize_dict(scores)
    elif qsource == "iql" and iql is not None:
        ctx = _candidate_context(cand_rec, pop)
        if hasattr(iql, "score_candidates"):
            scores = iql.score_candidates(int(user_id), cand, sset, candidate_context=ctx)
        else:
            scores = {i: float(iql.Q.get((int(user_id), int(i)), 0.0)) for i in cand}
        return _normalize_dict(scores)
    else:
        return {i: 0.0 for i in cand}


def _effective_sample_size(w: List[float]) -> float:
    arr = np.asarray(w, dtype=float)
    denom = float(np.sum(arr ** 2))
    if denom <= 0:
        return 0.0
    num = float(np.sum(arr)) ** 2
    return float(num / denom)


def _weight_quantiles(values: List[float], prefix: str) -> Dict[str, float]:
    if not values:
        return {
            f"{prefix}_p50": 0.0,
            f"{prefix}_p90": 0.0,
            f"{prefix}_p95": 0.0,
            f"{prefix}_p99": 0.0,
            f"{prefix}_max": 0.0,
        }
    arr = np.asarray(values, dtype=float)
    return {
        f"{prefix}_p50": float(np.quantile(arr, 0.50)),
        f"{prefix}_p90": float(np.quantile(arr, 0.90)),
        f"{prefix}_p95": float(np.quantile(arr, 0.95)),
        f"{prefix}_p99": float(np.quantile(arr, 0.99)),
        f"{prefix}_max": float(np.max(arr)),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Offline Policy Evaluation (IPS/SNIPS/DR) for K=1 logs (M5)")
    p.add_argument("--processed_dir", type=str, required=True)
    p.add_argument("--candidates_path", type=str, required=True, help="Candidates JSONL used to define action space per user")
    p.add_argument("--logs_path", type=str, required=True, help="JSONL of logged events from gen_logs.py")
    p.add_argument("--target", choices=["softmax-pop", "softmax-itemknn", "softmax-iql", "epsgreedy-pop"], required=True)
    p.add_argument("--model_path", type=str, default=None, help="Pickle path for itemknn/iql if target needs it")
    p.add_argument("--qsource", choices=["iql", "itemknn", "pop", "none"], default="pop")
    p.add_argument("--q_model_path", type=str, default=None, help="Pickle path for qsource model if needed")
    p.add_argument("--temperature", type=float, default=1.0, help="Softmax temperature for target")
    p.add_argument("--epsilon", type=float, default=0.05, help="Epsilon for epsgreedy target")
    p.add_argument("--weight_clip", type=float, default=None, help="Optional clipping threshold for importance weights")
    p.add_argument("--min_propensity", type=float, default=1e-6)
    p.add_argument("--output_name", type=str, default=None, help="Optional output folder name for clipping/Q-model sensitivity runs")
    p.add_argument("--analysis_seed", type=int, default=42)
    p.add_argument("--exp_id", type=str, default="m5")
    p.add_argument("--log_dir", type=str, default="outputs")
    args = p.parse_args()

    users, items, inter, train, val, test = load_processed(args.processed_dir)
    seen = seen_items_from_train(train)
    pop = popularity_from_train(train).to_dict()
    cands = _read_candidates(Path(args.candidates_path))

    itemknn = None
    iql = None
    if args.target in ("softmax-itemknn",) and args.model_path:
        import pickle
        with open(args.model_path, "rb") as f:
            itemknn = pickle.load(f)
    if args.target in ("softmax-iql",) and args.model_path:
        import pickle
        with open(args.model_path, "rb") as f:
            iql = pickle.load(f)

    q_itemknn = None
    q_iql = None
    if args.qsource == "itemknn" and args.q_model_path:
        import pickle
        with open(args.q_model_path, "rb") as f:
            q_itemknn = pickle.load(f)
    if args.qsource == "iql" and args.q_model_path:
        import pickle
        with open(args.q_model_path, "rb") as f:
            q_iql = pickle.load(f)

    rewards: List[float] = []
    weights: List[float] = []
    raw_weights: List[float] = []
    q_logged: List[float] = []
    v_targets: List[float] = []
    n = 0
    n_total_logs = 0
    n_candidate_supported = 0
    avg_logged = 0.0
    weighted_rows: List[Dict[str, float | int | str]] = []

    with Path(args.logs_path).open() as f:
        for line in f:
            ev = json.loads(line)
            n_total_logs += 1
            u = int(ev["user_id"])
            a = int(ev["item_id"])
            r = float(ev["reward"])
            pb = max(float(ev["propensity"]), float(args.min_propensity))
            cand_rec = cands.get(u, {"items": []})
            cand_items = cand_rec.get("items", [])
            if not cand_items or a not in cand_items:
                continue
            n_candidate_supported += 1
            probs_t = _target_policy_probs(args.target, u, cand_rec, seen, pop, itemknn, iql, args.temperature, args.epsilon)
            pt = float(probs_t.get(a, 0.0))
            if pt <= 0:
                continue
            w_raw = pt / pb
            w = min(w_raw, float(args.weight_clip)) if args.weight_clip is not None else w_raw

            if args.qsource == "none":
                q_u = {i: 0.0 for i in cand_items if i not in seen.get(u, set())}
            else:
                q_u = _q_baseline(args.qsource, u, cand_rec, seen, pop, q_itemknn, q_iql)

            v_hat = 0.0
            for i, p_i in probs_t.items():
                v_hat += p_i * float(q_u.get(i, 0.0))

            rewards.append(r)
            raw_weights.append(w_raw)
            weights.append(w)
            q_logged.append(float(q_u.get(a, 0.0)))
            v_targets.append(v_hat)
            avg_logged += r
            n += 1
            weighted_rows.append(
                {
                    "user_id": u,
                    "item_id": a,
                    "reward": r,
                    "propensity": pb,
                    "target_prob": pt,
                    "w_raw": w_raw,
                    "w": w,
                    "q_logged": float(q_u.get(a, 0.0)),
                    "v_target": float(v_hat),
                }
            )

    avg_logged = float(avg_logged / n) if n > 0 else 0.0
    fraction_clipped = (
        float(np.mean(np.asarray(raw_weights, dtype=float) > float(args.weight_clip)))
        if raw_weights and args.weight_clip is not None else 0.0
    )
    out_metrics = {
        "n_events": n,
        "n_total_logged_events": int(n_total_logs),
        "n_candidate_supported_events": int(n_candidate_supported),
        "n_users": int(len({int(row["user_id"]) for row in weighted_rows})),
        "candidate_support_fraction": float(n_candidate_supported / n_total_logs) if n_total_logs else 0.0,
        "overlap_fraction": float(n / n_total_logs) if n_total_logs else 0.0,
        "avg_logged_reward": avg_logged,
        "ips": ips(rewards, weights),
        "snips": snips(rewards, weights),
        "dr": doubly_robust(rewards, weights, q_logged, v_targets),
        "ess": _effective_sample_size(weights),
        "ess_raw": _effective_sample_size(raw_weights),
        "ess_fraction": float(_effective_sample_size(weights) / n) if n else 0.0,
        "ess_raw_fraction": float(_effective_sample_size(raw_weights) / n) if n else 0.0,
        "mean_weight": float(np.mean(weights)) if weights else 0.0,
        "mean_weight_raw": float(np.mean(raw_weights)) if raw_weights else 0.0,
        "max_weight": float(np.max(weights)) if weights else 0.0,
        "p95_weight": float(np.quantile(weights, 0.95)) if weights else 0.0,
        "fraction_clipped": fraction_clipped,
        "weight_clip": args.weight_clip,
        "qsource": args.qsource,
        "analysis_seed": int(args.analysis_seed),
        "policy_scoring": "candidate_aware_iql" if args.target == "softmax-iql" else args.target,
        **_weight_quantiles(weights, "weight"),
        **_weight_quantiles(raw_weights, "weight_raw"),
    }

    output_name = str(args.output_name or args.target)
    out_dir = Path(args.log_dir) / args.exp_id / "ope" / output_name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(out_metrics, indent=2))
    with (out_dir / "events_with_weights.jsonl").open("w") as fw:
        for row in weighted_rows:
            fw.write(json.dumps(row) + "\n")
    record_run(out_dir, vars(args), extra={"n_events": n})
    print(json.dumps(out_metrics, indent=2))
    print(f"[M5] wrote OPE metrics -> {out_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
