from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Set

import math
import numpy as np

from rga.bandit.dataset import make_bandit_dataset
from rga.data.processed import load_processed, popularity_from_train


@dataclass
class UCBRanker:
    """Item-level UCB baseline for sparse reward recommendation."""
    alpha: float = 1.0
    lambda_pop: float = 0.05
    seed: int = 42

    item_sum: Dict[int, float] = field(default_factory=dict)
    item_count: Dict[int, int] = field(default_factory=dict)
    item_pop: Dict[int, int] = field(default_factory=dict)
    global_mean: float = 0.0
    total_count: int = 0

    def fit(self, processed_dir: str, **reward_kwargs) -> "UCBRanker":
        _, _, _, train, _, _ = load_processed(processed_dir)
        self.item_pop = {int(i): int(c) for i, c in popularity_from_train(train).to_dict().items()}
        trans = make_bandit_dataset(processed_dir, recent_k=3, **reward_kwargs)
        rewards = []
        for tr in trans:
            item = int(tr.item_id)
            r = float(tr.reward)
            self.item_sum[item] = self.item_sum.get(item, 0.0) + r
            self.item_count[item] = self.item_count.get(item, 0) + 1
            rewards.append(r)
        self.total_count = len(rewards)
        self.global_mean = float(np.mean(rewards)) if rewards else 0.0
        return self

    def score_candidates(self, user_id: int, candidates: List[int], seen: Set[int], candidate_context=None) -> Dict[int, float]:
        max_pop = max(self.item_pop.values()) if self.item_pop else 1.0
        logn = math.log(max(2, self.total_count + 1))
        scores: Dict[int, float] = {}
        for i in candidates:
            i = int(i)
            if i in seen:
                continue
            n = int(self.item_count.get(i, 0))
            mean = float(self.item_sum.get(i, 0.0)) / float(n) if n > 0 else self.global_mean
            bonus = float(self.alpha) * math.sqrt(logn / float(n + 1))
            pop = float(self.item_pop.get(i, 0)) / float(max_pop)
            scores[i] = mean + bonus + float(self.lambda_pop) * pop
        return scores

    def rank_from_candidates(self, user_id: int, candidates: List[int], seen: Set[int], k: int, candidate_context=None) -> List[int]:
        scores = self.score_candidates(user_id, candidates, seen, candidate_context=candidate_context)
        return [i for i, _ in sorted(scores.items(), key=lambda x: (-x[1], x[0]))][:k]
