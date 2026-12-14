from __future__ import annotations

"""Fast ItemKNN baseline.

This implementation builds a sparse top-K item-item cosine similarity matrix once using the
`implicit` package, then uses sparse ops to score recommendations.

Training requires `implicit`:
    pip install implicit

Inference/evaluation does NOT require implicit because we only pickle SciPy matrices + dicts.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp


@dataclass
class ItemKNNRecommender:
    n_items: int = 0
    topn_sim: int = 50
    # Kept for API compatibility; not enforced in the fast implementation.
    min_overlap: int = 1
    # Controls implicit's multithreading during similarity construction.
    num_threads: int = 0

    # Learned artifacts (picklable)
    similarity: sp.csr_matrix | None = None  # shape: [n_items, n_items]
    item_pop: Dict[int, int] = field(default_factory=dict)
    pop_ranked: List[int] = field(default_factory=list)

    def fit(self, train_df: pd.DataFrame) -> "ItemKNNRecommender":
        """Fit ItemKNN by building a sparse top-K item-item cosine similarity matrix."""
        if train_df.empty:
            raise ValueError("train_df is empty")

        # Infer sizes
        n_users = int(train_df["user_id"].max()) + 1
        self.n_items = int(train_df["item_id"].max()) + 1

        # Popularity fallback (also used in some entrypoints)
        self.item_pop = train_df.groupby("item_id").size().to_dict()
        self.pop_ranked = [int(i) for i, _ in sorted(self.item_pop.items(), key=lambda x: (-x[1], x[0]))]

        # Build user-items matrix (users x items)
        u = train_df["user_id"].to_numpy(dtype=np.int32, copy=False)
        i = train_df["item_id"].to_numpy(dtype=np.int32, copy=False)
        data = np.ones_like(u, dtype=np.float32)
        user_items = sp.csr_matrix((data, (u, i)), shape=(n_users, self.n_items), dtype=np.float32)

        # Fit implicit cosine KNN.
        # IMPORTANT: implicit.nearest_neighbours.CosineRecommender.fit expects a user-items matrix
        # (users x items). Passing user_items.T here would make it learn a users x users similarity.
        try:
            from implicit.nearest_neighbours import CosineRecommender
            model = CosineRecommender(K=int(self.topn_sim), num_threads=int(self.num_threads))
            model.fit(user_items)  # <-- correct orientation

            # Prefer taking the similarity matrix directly (already top-K, compact)
            sim = getattr(model, "similarity", None)
            if sim is None:
                # Fallback: build CSR similarity from per-item queries.
                rows: List[int] = []
                cols: List[int] = []
                vals: List[float] = []
                for it in range(self.n_items):
                    ids, scores = model.similar_items(it, N=int(self.topn_sim) + 1)
                    for j, s in zip(ids, scores):
                        j = int(j)
                        if j == it:
                            continue
                        rows.append(it)
                        cols.append(j)
                        vals.append(float(s))
                sim = sp.csr_matrix(
                    (np.array(vals, dtype=np.float32), (np.array(rows), np.array(cols))),
                    shape=(self.n_items, self.n_items),
                )
        except Exception:
            # Dependency-free fallback used in lightweight environments/tests.
            # Compute item-item cosine from sparse co-occurrence and keep top-K per row.
            item_users = user_items.T.tocsr()  # [items, users]
            norms = np.sqrt(item_users.multiply(item_users).sum(axis=1)).A1 + 1e-9
            sim_full = (item_users @ item_users.T).tocsr().astype(np.float32)

            rows: List[int] = []
            cols: List[int] = []
            vals: List[float] = []
            for it in range(self.n_items):
                row = sim_full.getrow(it)
                if row.nnz == 0:
                    continue
                idx = row.indices
                data = row.data / (norms[it] * norms[idx])
                mask = idx != it
                idx = idx[mask]
                data = data[mask]
                if idx.size == 0:
                    continue
                kk = min(int(self.topn_sim), idx.size)
                part = np.argpartition(-data, kth=kk - 1)[:kk]
                order = np.lexsort((idx[part], -data[part]))
                top_idx = idx[part][order]
                top_val = data[part][order]
                rows.extend([it] * len(top_idx))
                cols.extend(top_idx.tolist())
                vals.extend(top_val.astype(np.float32).tolist())
            sim = sp.csr_matrix(
                (np.array(vals, dtype=np.float32), (np.array(rows), np.array(cols))),
                shape=(self.n_items, self.n_items),
            )

        self.similarity = sim.tocsr().astype(np.float32)
        return self

    def _ensure_pop_ranked(self) -> None:
        # Backwards compatibility for old pickles.
        if not self.pop_ranked and self.item_pop:
            self.pop_ranked = [int(i) for i, _ in sorted(self.item_pop.items(), key=lambda x: (-x[1], x[0]))]

    def _similar_items(self, item: int) -> List[Tuple[int, float]]:
        """Return (neighbor_item, similarity) list for `item` (topn_sim)."""
        if self.similarity is None:
            raise RuntimeError("Model not fit")

        item = int(item)
        if item < 0 or item >= self.n_items:
            return []

        row = self.similarity.getrow(item)
        if row.nnz == 0:
            return []

        idx = row.indices
        data = row.data

        # Sort descending by similarity
        order = np.argsort(-data)
        out: List[Tuple[int, float]] = []
        for j, s in zip(idx[order], data[order]):
            j = int(j)
            if j == item:
                continue
            out.append((j, float(s)))
            if len(out) >= self.topn_sim:
                break
        return out

    def recommend(self, user_id: int, seen: Set[int], k: int) -> List[int]:
        """Recommend top-k items for a user given their seen set."""
        if self.similarity is None:
            raise RuntimeError("Model not fit")

        self._ensure_pop_ranked()
        seen = set(int(x) for x in seen)
        k = int(k)

        # If no history, fall back to popularity.
        if not seen:
            recs: List[int] = []
            for it in self.pop_ranked:
                recs.append(int(it))
                if len(recs) >= k:
                    return recs
            # deterministic backfill
            picked = set(recs)
            for it in range(self.n_items):
                if it in picked:
                    continue
                recs.append(int(it))
                if len(recs) >= k:
                    break
            return recs

        # Sparse user vector (1 x n_items) with ones at seen positions
        seen_idx = np.fromiter(seen, dtype=np.int32)
        data = np.ones_like(seen_idx, dtype=np.float32)
        user_vec = sp.csr_matrix(
            (data, (np.zeros_like(seen_idx), seen_idx)),
            shape=(1, self.n_items),
            dtype=np.float32,
        )

        # Score = user_vec @ similarity  -> sparse row with <= |seen|*K nonzeros
        scores_row: sp.csr_matrix = user_vec @ self.similarity

        idx = scores_row.indices
        vals = scores_row.data
        if idx.size == 0:
            # No neighbor scores; popularity fallback
            recs: List[int] = []
            for it in self.pop_ranked:
                if it in seen:
                    continue
                recs.append(int(it))
                if len(recs) >= k:
                    return recs
            return recs

        # Remove already-seen items from candidate list
        mask = ~np.isin(idx, seen_idx)
        idx = idx[mask]
        vals = vals[mask]

        recs: List[int] = []
        if idx.size > 0:
            # Top-k without sorting the entire vector
            kk = min(k, idx.size)
            part = np.argpartition(-vals, kth=kk - 1)[:kk]
            # Stable tie-break: (-score, item_id)
            order = np.lexsort((idx[part], -vals[part]))
            recs = [int(x) for x in idx[part][order].tolist()]

        # Fill remaining slots from popularity ranking
        if len(recs) < k:
            picked = set(recs)
            for it in self.pop_ranked:
                if it in seen or it in picked:
                    continue
                recs.append(int(it))
                picked.add(int(it))
                if len(recs) >= k:
                    return recs

        # Deterministic last-resort backfill
        if len(recs) < k:
            picked = set(recs)
            for it in range(self.n_items):
                if it in seen or it in picked:
                    continue
                recs.append(int(it))
                if len(recs) >= k:
                    break

        return recs[:k]
