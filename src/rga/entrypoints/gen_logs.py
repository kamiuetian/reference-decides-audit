
from __future__ import annotations
import argparse, json, math, random, time
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

from rga.data.processed import load_processed, seen_items_from_train, popularity_from_train
from rga.models.baselines.itemknn import ItemKNNRecommender
from rga.models.ranker_iql.tabular_iql import TabularIQL
from rga.utils.run import record_run

def _read_candidates(path: Path) -> Dict[int, List[int]]:
    out: Dict[int, List[int]] = {}
    with path.open() as f:
        for line in f:
            obj = json.loads(line)
            out[int(obj["user_id"])] = [int(x) for x in obj["candidates"]]
    return out

def _normalize(scores: Dict[int, float]) -> Dict[int, float]:
    if not scores:
        return {}
    vals = list(scores.values())
    mx = max(vals) if vals else 1.0
    mn = min(vals) if vals else 0.0
    rng = (mx - mn) if (mx - mn) > 1e-9 else 1.0
    return {i: (s - mn) / rng for i, s in scores.items()}

def _softmax_prob(scores: Dict[int, float], temperature: float = 1.0) -> Dict[int, float]:
    if not scores:
        return {}
    # scale to [0,1] then divide by temperature
    sc = {i: (s / max(1e-9, temperature)) for i, s in _normalize(scores).items()}
    arr_i = list(sc.keys())
    arr_s = np.array([sc[i] for i in arr_i], dtype=float)
    arr_s = arr_s - arr_s.max()
    exps = np.exp(arr_s)
    probs = exps / np.sum(exps)
    return {i: float(p) for i, p in zip(arr_i, probs)}

def _pick_with_probs(probs: Dict[int, float], rng: random.Random) -> int:
    items, ps = zip(*probs.items())
    r = rng.random()
    c = 0.0
    for it, p in zip(items, ps):
        c += p
        if r <= c:
            return int(it)
    return int(items[-1])

def main() -> None:
    p = argparse.ArgumentParser(description="Generate synthetic logged events (K=1) for OPE (M5)")
    p.add_argument("--processed_dir", type=str, required=True)
    p.add_argument("--candidates_path", type=str, required=True)
    p.add_argument("--split", choices=["val","test"], default="test", help="Which split defines ground-truth positives")
    p.add_argument("--policy", choices=["softmax-pop","softmax-itemknn","softmax-iql","epsgreedy-pop"], required=True)
    p.add_argument("--model_path", type=str, default=None, help="Pickle path for itemknn or iql (if needed)")
    p.add_argument("--temperature", type=float, default=1.0, help="Softmax temperature (lower = peakier)")
    p.add_argument("--epsilon", type=float, default=0.05, help="Epsilon for epsgreedy")
    p.add_argument("--exp_id", type=str, default="m5")
    p.add_argument("--log_dir", type=str, default="outputs")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    users, items, inter, train, val, test = load_processed(args.processed_dir)
    pop = popularity_from_train(train).to_dict()
    seen = seen_items_from_train(train)
    cands = _read_candidates(Path(args.candidates_path))

    # ground-truth positives from split
    split_df = val if args.split == "val" else test
    positives = {int(u): set(int(i) for i in g["item_id"].tolist()) for u, g in split_df.groupby("user_id")}

    # optional models
    itemknn = None
    iql = None
    if args.policy in ("softmax-itemknn",) and args.model_path:
        import pickle
        with open(args.model_path, "rb") as f:
            itemknn = pickle.load(f)
    if args.policy in ("softmax-iql",) and args.model_path:
        import pickle
        with open(args.model_path, "rb") as f:
            iql = pickle.load(f)

    rng = random.Random(args.seed)
    out_dir = Path(args.log_dir) / args.exp_id / "logs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.split}_k1.jsonl"

    n_events = 0
    n_users = 0
    with out_path.open("w") as fw:
        for u in users["user_id"].tolist():
            cand = cands.get(int(u), [])
            if not cand:
                continue
            sset = seen.get(int(u), set())
            # build scores per policy
            if args.policy == "softmax-pop":
                scores = {i: float(pop.get(i, 0)) for i in cand if i not in sset}
                probs = _softmax_prob(scores, temperature=args.temperature)
            elif args.policy == "softmax-itemknn":
                if itemknn is None:
                    continue
                # score candidates via neighbor aggregation (like recommend without backfill)
                scores = {}
                for it in list(sset)[:50]:  # only a few recent for speed
                    for j, s in itemknn._similar_items(it):
                        if j in sset or j not in cand:
                            continue
                        scores[j] = scores.get(j, 0.0) + float(s)
                if not scores:
                    # Popularity fallback (fast model stores counts directly)
                    scores = {i: float(itemknn.item_pop.get(i, 0)) for i in cand if i not in sset}
                probs = _softmax_prob(scores, temperature=args.temperature)
            elif args.policy == "softmax-iql":
                if iql is None:
                    continue
                scores = {i: float(iql.Q.get((int(u), int(i)), 0.0)) for i in cand if i not in sset}
                probs = _softmax_prob(scores, temperature=args.temperature)
            elif args.policy == "epsgreedy-pop":
                scores = {i: float(pop.get(i, 0)) for i in cand if i not in sset}
                if not scores:
                    continue
                # identify greedy action (top1 by score; tie -> smallest id)
                top1 = sorted(scores.items(), key=lambda x: (-x[1], x[0]))[0][0]
                # epsilon-greedy distribution on K=1
                c = len(scores)
                uniform = {i: 1.0 / c for i in scores.keys()}
                probs = {i: (1.0 - args.epsilon) * (1.0 if i == top1 else 0.0) + args.epsilon * uniform[i] for i in scores.keys()}
            else:
                continue

            if not probs:
                continue
            # sample one item
            a = _pick_with_probs(probs, rng)
            pb = float(probs[a])
            r = 1.0 if a in positives.get(int(u), set()) else 0.0

            event = {
                "user_id": int(u),
                "item_id": int(a),
                "reward": float(r),
                "propensity": pb,
                "policy": args.policy,
                "split": args.split,
                "cand_size": int(len(cand)),
            }
            fw.write(json.dumps(event) + "\n")
            n_events += 1
            n_users += 1

    # log metadata
    record_run(out_dir, vars(args), extra={"n_events": n_events, "n_users": n_users})
    print(f"[M5] wrote logs to {out_path} with {n_events} events")

if __name__ == "__main__":
    main()