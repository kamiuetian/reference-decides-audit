from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Set

import numpy as np

from rga.bandit.dataset import make_bandit_dataset
from rga.data.processed import load_processed, popularity_from_train


@dataclass
class ThompsonSamplingRanker:
    """Beta-Bernoulli Thompson sampling baseline using normalized logged rewards."""
    lambda_pop: float = 0.05
    seed: int = 42

    alpha: Dict[int, float] = field(default_factory=dict)
    beta: Dict[int, float] = field(default_factory=dict)
    item_pop: Dict[int, int] = field(default_factory=dict)

    def fit(self, processed_dir: str, **reward_kwargs) -> "ThompsonSamplingRanker":
        _, _, _, train, _, _ = load_processed(processed_dir)
        self.item_pop = {int(i): int(c) for i, c in popularity_from_train(train).to_dict().items()}
        trans = make_bandit_dataset(processed_dir, recent_k=3, **reward_kwargs)
        for tr in trans:
            item = int(tr.item_id)
            # Normalize shaped/explicit rewards to a bounded pseudo-success for Beta posterior.
            r = float(tr.reward)
            success = max(0.0, min(1.0, r))
            self.alpha[item] = self.alpha.get(item, 1.0) + success
            self.beta[item] = self.beta.get(item, 1.0) + (1.0 - success)
        return self

    def score_candidates(self, user_id: int, candidates: List[int], seen: Set[int], candidate_context=None) -> Dict[int, float]:
        rng = np.random.default_rng(int(self.seed) + int(user_id))
        max_pop = max(self.item_pop.values()) if self.item_pop else 1.0
        scores: Dict[int, float] = {}
        for i in candidates:
            i = int(i)
            if i in seen:
                continue
            a = float(self.alpha.get(i, 1.0))
            b = float(self.beta.get(i, 1.0))
            sample = float(rng.beta(a, b))
            pop = float(self.item_pop.get(i, 0)) / float(max_pop)
            scores[i] = sample + float(self.lambda_pop) * pop
        return scores

    def rank_from_candidates(self, user_id: int, candidates: List[int], seen: Set[int], k: int, candidate_context=None) -> List[int]:
        scores = self.score_candidates(user_id, candidates, seen, candidate_context=candidate_context)
        return [i for i, _ in sorted(scores.items(), key=lambda x: (-x[1], x[0]))][:k]
