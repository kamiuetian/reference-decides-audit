from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Set

import pandas as pd


@dataclass
class PopularityRecommender:
    """Popularity baseline.

    NOTE: ranking MUST be precomputed once.

    The original implementation sorted all items on every `recommend()` call.
    That becomes catastrophically slow when evaluating across many users.
    """

    n_items: int
    item_pop: Dict[int, int]
    ranked_items: List[int] | None = None

    @classmethod
    def from_train(cls, train_df: pd.DataFrame) -> "PopularityRecommender":
        counts = train_df.groupby("item_id").size().to_dict()
        n_items = int(train_df["item_id"].max()) + 1 if "item_id" in train_df.columns else (max(counts.keys()) + 1)
        ranked = [int(i) for i, _ in sorted(counts.items(), key=lambda x: (-x[1], x[0]))]
        return cls(n_items=n_items, item_pop=counts, ranked_items=ranked)

    def _ensure_ranked(self) -> None:
        # Backwards compatibility for old pickles that don't have ranked_items.
        if self.ranked_items is None:
            self.ranked_items = [int(i) for i, _ in sorted(self.item_pop.items(), key=lambda x: (-x[1], x[0]))]

    def recommend(self, user_id: int, seen: Set[int], k: int) -> List[int]:
        self._ensure_ranked()
        assert self.ranked_items is not None

        recs: List[int] = []
        for i in self.ranked_items:
            if i in seen:
                continue
            recs.append(int(i))
            if len(recs) >= k:
                return recs

        # If there are holes (items never seen in training), backfill deterministically.
        if len(recs) < k:
            for i in range(self.n_items):
                if i in seen:
                    continue
                if i in self.item_pop:
                    continue
                recs.append(int(i))
                if len(recs) >= k:
                    break

        return recs
