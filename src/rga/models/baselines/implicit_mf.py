from __future__ import annotations

"""Fast matrix-factorization baselines using `implicit`.

This module provides two scalable baselines:
  - Implicit ALS (Alternating Least Squares)
  - Implicit BPR (Bayesian Personalized Ranking)

Training requires the `implicit` package:
    pip install implicit

Exposed API:
    .fit(train_df)
    .recommend(user_id, seen_set, k)
    .recommend_all(user_items_csr, N)
    .recommend_for_users(user_ids, user_items_csr, N)

Compatibility note:
Some Kaggle/Colab environments ship `implicit` builds that support batched
`model.recommend(userids, user_items[userids], ...)` but do not expose a
`.recommend_all(...)` helper on the model object. This wrapper implements
`recommend_all()` and `recommend_for_users()` on top of batched recommend calls,
with a safe per-user fallback.
"""

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set

import numpy as np
import pandas as pd
import scipy.sparse as sp


def _build_user_items(train_df: pd.DataFrame, n_users: int, n_items: int) -> sp.csr_matrix:
    """Build a users×items CSR matrix with 1.0 at observed interactions."""
    u = train_df["user_id"].to_numpy(dtype=np.int32, copy=False)
    i = train_df["item_id"].to_numpy(dtype=np.int32, copy=False)
    data = np.ones_like(u, dtype=np.float32)
    return sp.csr_matrix((data, (u, i)), shape=(n_users, n_items), dtype=np.float32)


def _topk_from_scores(scores: np.ndarray, k: int) -> List[int]:
    """Return top-k indices (descending score) with deterministic tie-break."""
    k = int(k)
    if k <= 0 or scores.size == 0:
        return []
    if scores.size <= k:
        idx = np.argsort(-scores)
        return [int(x) for x in idx]
    part = np.argpartition(-scores, kth=k - 1)[:k]
    # deterministic tie-break: (-score, item_id)
    order = np.lexsort((part, -scores[part]))
    return [int(x) for x in part[order]]


def _normalize_ids_array(ids: object, N: int) -> np.ndarray:
    arr = np.asarray(ids, dtype=np.int32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[1] < N:
        out = np.full((arr.shape[0], N), -1, dtype=np.int32)
        out[:, : arr.shape[1]] = arr
        return out
    return arr[:, :N]


def _single_user_recommend(
    model: object,
    user_id: int,
    user_row: sp.csr_matrix,
    N: int,
    filter_already_liked_items: bool = True,
) -> List[int]:
    """Compatibility wrapper for a single user across implicit versions."""
    try:
        ids, _ = model.recommend(
            int(user_id),
            user_row,
            N=int(N),
            filter_already_liked_items=filter_already_liked_items,
        )
    except TypeError:
        ids, _ = model.recommend(int(user_id), user_row, N=int(N))

    ids_arr = np.asarray(ids, dtype=np.int32).reshape(-1)
    return [int(x) for x in ids_arr[: int(N)] if int(x) >= 0]


def _batch_recommend_ids(
    model: object,
    user_ids: Sequence[int],
    user_items: sp.csr_matrix,
    N: int,
    filter_already_liked_items: bool = True,
    batch_size: int = 2048,
) -> np.ndarray:
    """Batch recommend using implicit's batched `recommend` when available.

    Falls back to per-user calls if the installed implicit build rejects batch
    inputs for a given model/version.
    """
    user_ids_arr = np.asarray(list(user_ids), dtype=np.int32)
    N = int(N)
    out = np.full((len(user_ids_arr), N), -1, dtype=np.int32)

    if len(user_ids_arr) == 0:
        return out

    for start in range(0, len(user_ids_arr), int(batch_size)):
        end = min(len(user_ids_arr), start + int(batch_size))
        batch = user_ids_arr[start:end]
        batch_ui = user_items[batch]

        used_batch_api = False
        try:
            ids, _ = model.recommend(
                batch,
                batch_ui,
                N=N,
                filter_already_liked_items=filter_already_liked_items,
            )
            ids_arr = _normalize_ids_array(ids, N)
            width = min(N, ids_arr.shape[1])
            out[start:end, :width] = ids_arr[:, :width]
            used_batch_api = True
        except TypeError:
            try:
                ids, _ = model.recommend(batch, batch_ui, N=N)
                ids_arr = _normalize_ids_array(ids, N)
                width = min(N, ids_arr.shape[1])
                out[start:end, :width] = ids_arr[:, :width]
                used_batch_api = True
            except Exception:
                used_batch_api = False
        except Exception:
            used_batch_api = False

        if used_batch_api:
            continue

        # Safe fallback: one user at a time
        for row_offset, u in enumerate(batch.tolist()):
            row = user_items[int(u)]
            recs = _single_user_recommend(
                model,
                int(u),
                row,
                N=N,
                filter_already_liked_items=filter_already_liked_items,
            )
            if recs:
                width = min(N, len(recs))
                out[start + row_offset, :width] = np.asarray(recs[:width], dtype=np.int32)

    return out


@dataclass
class ImplicitALSRecommender:
    factors: int = 64
    iterations: int = 15
    regularization: float = 0.01
    alpha: float = 1.0
    num_threads: int = 0
    seed: int = 42

    # learned
    model: Optional[object] = None
    n_users: int = 0
    n_items: int = 0

    # fallback popularity
    item_pop: Dict[int, int] = field(default_factory=dict)
    pop_ranked: List[int] = field(default_factory=list)

    def fit(self, train_df: pd.DataFrame) -> "ImplicitALSRecommender":
        if train_df.empty:
            raise ValueError("train_df is empty")

        self.n_users = int(train_df["user_id"].max()) + 1
        self.n_items = int(train_df["item_id"].max()) + 1

        # popularity fallback
        self.item_pop = train_df.groupby("item_id").size().to_dict()
        self.pop_ranked = [int(i) for i, _ in sorted(self.item_pop.items(), key=lambda x: (-x[1], x[0]))]

        # implicit ALS expects a users×items CSR matrix.
        user_items = _build_user_items(train_df, self.n_users, self.n_items)

        try:
            from implicit.als import AlternatingLeastSquares
        except Exception as e:  # pragma: no cover
            raise ImportError(
                "ImplicitALSRecommender requires the 'implicit' package. Install with: pip install implicit"
            ) from e

        kwargs = dict(
            factors=int(self.factors),
            iterations=int(self.iterations),
            regularization=float(self.regularization),
            alpha=float(self.alpha),
            num_threads=int(self.num_threads),
        )
        try:
            kwargs["random_state"] = int(self.seed)
        except Exception:
            pass

        m = AlternatingLeastSquares(**kwargs)
        m.fit(user_items)
        self.model = m
        return self

    def _ensure_pop_ranked(self) -> None:
        if not self.pop_ranked and self.item_pop:
            self.pop_ranked = [int(i) for i, _ in sorted(self.item_pop.items(), key=lambda x: (-x[1], x[0]))]

    def recommend(self, user_id: int, seen: Set[int], k: int) -> List[int]:
        """Single-user recommend (batch methods are faster for evaluation)."""
        if self.model is None:
            raise RuntimeError("Model not fit")
        self._ensure_pop_ranked()

        user_id = int(user_id)
        k = int(k)
        seen = set(int(x) for x in seen)

        # cold-start user fallback
        if not seen:
            recs: List[int] = []
            for it in self.pop_ranked:
                recs.append(int(it))
                if len(recs) >= k:
                    return recs
            used = set(recs)
            for it in range(self.n_items):
                if it not in used:
                    recs.append(int(it))
                    if len(recs) >= k:
                        break
            return recs

        uf = self.model.user_factors[user_id]
        scores = self.model.item_factors @ uf
        if seen:
            scores[list(seen)] = -1e9
        top = _topk_from_scores(scores.astype(np.float32, copy=False), k)

        if len(top) < k:
            picked = set(top)
            for it in self.pop_ranked:
                if it in seen or it in picked:
                    continue
                top.append(int(it))
                picked.add(int(it))
                if len(top) >= k:
                    break
        return top[:k]

    def recommend_all(self, user_items: sp.csr_matrix, N: int, filter_already_liked_items: bool = True) -> np.ndarray:
        """Return top-N ids for all users as a (n_users, N) int32 array."""
        if self.model is None:
            raise RuntimeError("Model not fit")
        if user_items.shape != (self.n_users, self.n_items):
            raise ValueError(
                f"user_items has shape {user_items.shape}, expected {(self.n_users, self.n_items)}"
            )
        user_ids = np.arange(self.n_users, dtype=np.int32)
        return _batch_recommend_ids(
            self.model,
            user_ids,
            user_items,
            N=N,
            filter_already_liked_items=filter_already_liked_items,
        )

    def recommend_for_users(
        self,
        user_ids: Sequence[int],
        user_items: sp.csr_matrix,
        N: int,
        filter_already_liked_items: bool = True,
    ) -> Dict[int, List[int]]:
        if self.model is None:
            raise RuntimeError("Model not fit")
        user_ids = [int(u) for u in user_ids]
        ids = _batch_recommend_ids(
            self.model,
            user_ids,
            user_items,
            N=N,
            filter_already_liked_items=filter_already_liked_items,
        )
        return {u: [int(x) for x in row.tolist() if int(x) >= 0] for u, row in zip(user_ids, ids)}


@dataclass
class ImplicitBPRRecommender:
    factors: int = 64
    iterations: int = 50
    learning_rate: float = 0.05
    regularization: float = 0.01
    num_threads: int = 0
    seed: int = 42

    model: Optional[object] = None
    n_users: int = 0
    n_items: int = 0

    item_pop: Dict[int, int] = field(default_factory=dict)
    pop_ranked: List[int] = field(default_factory=list)

    def fit(self, train_df: pd.DataFrame) -> "ImplicitBPRRecommender":
        if train_df.empty:
            raise ValueError("train_df is empty")

        self.n_users = int(train_df["user_id"].max()) + 1
        self.n_items = int(train_df["item_id"].max()) + 1

        self.item_pop = train_df.groupby("item_id").size().to_dict()
        self.pop_ranked = [int(i) for i, _ in sorted(self.item_pop.items(), key=lambda x: (-x[1], x[0]))]

        # implicit BPR expects a users×items CSR matrix.
        user_items = _build_user_items(train_df, self.n_users, self.n_items)

        try:
            from implicit.bpr import BayesianPersonalizedRanking
        except Exception as e:  # pragma: no cover
            raise ImportError(
                "ImplicitBPRRecommender requires the 'implicit' package. Install with: pip install implicit"
            ) from e

        kwargs = dict(
            factors=int(self.factors),
            iterations=int(self.iterations),
            learning_rate=float(self.learning_rate),
            regularization=float(self.regularization),
            num_threads=int(self.num_threads),
        )
        try:
            kwargs["random_state"] = int(self.seed)
        except Exception:
            pass

        m = BayesianPersonalizedRanking(**kwargs)
        m.fit(user_items)
        self.model = m
        return self

    def _ensure_pop_ranked(self) -> None:
        if not self.pop_ranked and self.item_pop:
            self.pop_ranked = [int(i) for i, _ in sorted(self.item_pop.items(), key=lambda x: (-x[1], x[0]))]

    def recommend(self, user_id: int, seen: Set[int], k: int) -> List[int]:
        if self.model is None:
            raise RuntimeError("Model not fit")
        self._ensure_pop_ranked()

        user_id = int(user_id)
        k = int(k)
        seen = set(int(x) for x in seen)

        if not seen:
            recs: List[int] = []
            for it in self.pop_ranked:
                recs.append(int(it))
                if len(recs) >= k:
                    return recs
            used = set(recs)
            for it in range(self.n_items):
                if it not in used:
                    recs.append(int(it))
                    if len(recs) >= k:
                        break
            return recs

        uf = self.model.user_factors[user_id]
        scores = self.model.item_factors @ uf
        if seen:
            scores[list(seen)] = -1e9
        top = _topk_from_scores(scores.astype(np.float32, copy=False), k)

        if len(top) < k:
            picked = set(top)
            for it in self.pop_ranked:
                if it in seen or it in picked:
                    continue
                top.append(int(it))
                picked.add(int(it))
                if len(top) >= k:
                    break
        return top[:k]

    def recommend_all(self, user_items: sp.csr_matrix, N: int, filter_already_liked_items: bool = True) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model not fit")
        if user_items.shape != (self.n_users, self.n_items):
            raise ValueError(
                f"user_items has shape {user_items.shape}, expected {(self.n_users, self.n_items)}"
            )
        user_ids = np.arange(self.n_users, dtype=np.int32)
        return _batch_recommend_ids(
            self.model,
            user_ids,
            user_items,
            N=N,
            filter_already_liked_items=filter_already_liked_items,
        )

    def recommend_for_users(
        self,
        user_ids: Sequence[int],
        user_items: sp.csr_matrix,
        N: int,
        filter_already_liked_items: bool = True,
    ) -> Dict[int, List[int]]:
        if self.model is None:
            raise RuntimeError("Model not fit")
        user_ids = [int(u) for u in user_ids]
        ids = _batch_recommend_ids(
            self.model,
            user_ids,
            user_items,
            N=N,
            filter_already_liked_items=filter_already_liked_items,
        )
        return {u: [int(x) for x in row.tolist() if int(x) >= 0] for u, row in zip(user_ids, ids)}
