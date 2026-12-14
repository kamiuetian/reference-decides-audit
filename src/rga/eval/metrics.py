from __future__ import annotations
from typing import Iterable, List, Sequence, Set, Dict
import numpy as np

def precision_at_k(recs: Sequence[int], pos: Set[int], k: int) -> float:
    if k <= 0:
        return 0.0
    r = 0
    for i in recs[:k]:
        if i in pos:
            r += 1
    return float(r) / float(k)

def recall_at_k(recs: Sequence[int], pos: Set[int], k: int) -> float:
    if len(pos) == 0:
        return 0.0
    r = 0
    for i in recs[:k]:
        if i in pos:
            r += 1
    return float(r) / float(len(pos))

def hitrate_at_k(recs: Sequence[int], pos: Set[int], k: int) -> float:
    for i in recs[:k]:
        if i in pos:
            return 1.0
    return 0.0

def ndcg_at_k(recs: Sequence[int], pos: Set[int], k: int) -> float:
    # binary relevance
    if k <= 0:
        return 0.0
    dcg = 0.0
    for rank, item in enumerate(recs[:k], start=1):
        if item in pos:
            dcg += 1.0 / np.log2(rank + 1.0)
    # ideal DCG
    ideal_hits = min(len(pos), k)
    if ideal_hits == 0:
        return 0.0
    idcg = sum(1.0 / np.log2(r + 1.0) for r in range(1, ideal_hits + 1))
    return float(dcg / idcg) if idcg > 0 else 0.0

def novelty(recs: Sequence[int], popularity: Dict[int, int]) -> float:
    # inverse popularity; unseen items have pop=0
    vals = []
    for i in recs:
        c = popularity.get(i, 0)
        vals.append(1.0 / (1.0 + float(c)))
    return float(np.mean(vals)) if vals else 0.0

def diversity_unique_ratio(recs: Sequence[int]) -> float:
    k = len(recs)
    if k <= 1:
        return 0.0
    return float(len(set(recs))) / float(k)

def exploration_rate(recs: Sequence[int], popularity: Dict[int, int], tail_cut: float = 0.1) -> float:
    # consider long-tail as items outside the top `tail_cut` fraction by popularity rank
    if not popularity:
        return 0.0
    sorted_items = sorted(popularity.items(), key=lambda x: x[1], reverse=True)
    cutoff = int(len(sorted_items) * tail_cut)
    head = set(i for i, _ in sorted_items[:cutoff])
    tail_flags = [1.0 if (i not in head) else 0.0 for i in recs]
    return float(np.mean(tail_flags)) if tail_flags else 0.0

def aggregate_at_ks(recs_per_user: Dict[int, List[int]], positives_per_user: Dict[int, Set[int]],
                    ks: List[int], popularity: Dict[int, int]) -> Dict[str, float]:
    out = {}
    for k in ks:
        p = []; r = []; n = []; h = []
        for u, recs in recs_per_user.items():
            pos = positives_per_user.get(u, set())
            p.append(precision_at_k(recs, pos, k))
            r.append(recall_at_k(recs, pos, k))
            n.append(ndcg_at_k(recs, pos, k))
            h.append(hitrate_at_k(recs, pos, k))
        out[f"precision@{k}"] = float(np.mean(p)) if p else 0.0
        out[f"recall@{k}"]    = float(np.mean(r)) if r else 0.0
        out[f"ndcg@{k}"]      = float(np.mean(n)) if n else 0.0
        out[f"hr@{k}"]        = float(np.mean(h)) if h else 0.0
    kmax = max(ks) if ks else 10
    nov = []; divs = []; expl = []
    for u, recs in recs_per_user.items():
        nov.append(novelty(recs[:kmax], popularity))
        divs.append(diversity_unique_ratio(recs[:kmax]))
        expl.append(exploration_rate(recs[:kmax], popularity))
    out["novelty"] = float(np.mean(nov)) if nov else 0.0
    out["diversity"] = float(np.mean(divs)) if divs else 0.0
    out["exploration_rate"] = float(np.mean(expl)) if expl else 0.0
    return out
