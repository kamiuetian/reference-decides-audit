from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Set

import pandas as pd


@dataclass
class BehaviorCloningRanker:
    """Simple logged-policy imitation baseline for RQ2.

    This ranker does not optimize rewards. It imitates the behavior policy by
    learning item-transition frequencies from the logged training sequence and
    ranking candidate items by transition likelihood from the user's recent
    history, with a small popularity fallback.
    """
    recent_k: int = 5
    lambda_pop: float = 0.10
    seed: int = 42

    transition_scores: Dict[int, Dict[int, float]] = field(default_factory=dict)
    item_pop: Dict[int, int] = field(default_factory=dict)
    user_history: Dict[int, List[int]] = field(default_factory=dict)
    n_items: int = 0

    def fit(self, train_df: pd.DataFrame) -> "BehaviorCloningRanker":
        if train_df.empty:
            return self
        df = train_df.sort_values(["user_id", "timestamp"])
        self.n_items = int(df["item_id"].max()) + 1
        self.item_pop = {int(i): int(c) for i, c in df.groupby("item_id").size().to_dict().items()}

        transitions: Dict[int, Dict[int, float]] = {}
        histories: Dict[int, List[int]] = {}
        for u, g in df.groupby("user_id"):
            seq = [int(x) for x in g["item_id"].tolist()]
            histories[int(u)] = seq
            for a, b in zip(seq[:-1], seq[1:]):
                inner = transitions.setdefault(int(a), {})
                inner[int(b)] = inner.get(int(b), 0.0) + 1.0

        self.transition_scores = {}
        for a, d in transitions.items():
            total = float(sum(d.values())) or 1.0
            self.transition_scores[int(a)] = {int(b): float(v) / total for b, v in d.items()}
        self.user_history = histories
        return self

    def score_candidates(self, user_id: int, candidates: List[int], seen: Set[int], candidate_context=None) -> Dict[int, float]:
        hist = self.user_history.get(int(user_id), [])[-int(self.recent_k):]
        max_pop = max(self.item_pop.values()) if self.item_pop else 1.0
        cand_set = {int(i) for i in candidates if int(i) not in seen}
        scores: Dict[int, float] = {}
        if not cand_set:
            return scores
        for rank, prev_item in enumerate(reversed(hist), start=1):
            weight = 1.0 / float(rank)
            for item_id, prob in self.transition_scores.get(int(prev_item), {}).items():
                if int(item_id) in cand_set:
                    scores[int(item_id)] = scores.get(int(item_id), 0.0) + weight * float(prob)
        for item_id in cand_set:
            pop_score = float(self.item_pop.get(int(item_id), 0)) / float(max_pop)
            scores[int(item_id)] = scores.get(int(item_id), 0.0) + float(self.lambda_pop) * pop_score
        return scores

    def rank_from_candidates(self, user_id: int, candidates: List[int], seen: Set[int], k: int, candidate_context=None) -> List[int]:
        scores = self.score_candidates(user_id, candidates, seen, candidate_context=candidate_context)
        ranked = [i for i, _ in sorted(scores.items(), key=lambda x: (-x[1], x[0]))]
        return ranked[:k]
