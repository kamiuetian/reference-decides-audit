from __future__ import annotations
from typing import List, Sequence, Set, Dict
import numpy as np

def select_topk(scores: Dict[int, float], k: int, exclude: Set[int] | None = None) -> List[int]:
    exclude = exclude or set()
    items = [(i, s) for i, s in scores.items() if i not in exclude]
    items.sort(key=lambda x: (-x[1], x[0]))
    return [i for i, _ in items[:k]]

def epsilon_perturb(scores: Dict[int, float], eps: float, seed: int) -> Dict[int, float]:
    rng = np.random.default_rng(seed)
    max_s = max(scores.values()) if scores else 1.0
    scale = max(1e-6, max_s)
    return {i: (s + float(rng.random()) * eps * scale) for i, s in scores.items()}

def slate_reward(items: Sequence[int], positives: Set[int], position_discount: str = "log2") -> float:
    if not items:
        return 0.0
    reward = 0.0
    for rank, it in enumerate(items, start=1):
        rel = 1.0 if it in positives else 0.0
        if position_discount == "log2":
            discount = 1.0 / np.log2(rank + 1.0)
        elif position_discount == "one":
            discount = 1.0
        else:
            discount = 1.0 / np.log2(rank + 1.0)
        reward += rel * discount
    return float(reward)
