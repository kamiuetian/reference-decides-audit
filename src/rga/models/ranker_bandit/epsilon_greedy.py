from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Set
import pandas as pd
from rga.models.baselines.popularity import PopularityRecommender
from rga.bandit.slate import epsilon_perturb

@dataclass
class EpsGreedyRanker:
    epsilon: float = 0.05
    seed: int = 42
    n_items: int = 0
    pop: Dict[int, int] | None = None

    def fit(self, train_df: pd.DataFrame) -> "EpsGreedyRanker":
        base = PopularityRecommender.from_train(train_df)
        self.n_items = base.n_items
        self.pop = base.item_pop
        return self

    def rank_from_candidates(self, user_id: int, candidates: List[int], seen: Set[int], k: int) -> List[int]:
        scores = {int(i): float(self.pop.get(int(i), 0)) for i in candidates if int(i) not in seen}
        scores = epsilon_perturb(scores, self.epsilon, seed=self.seed + int(user_id))
        ranked = [i for i, _ in sorted(scores.items(), key=lambda x: (-x[1], x[0]))]
        return ranked[:k]
