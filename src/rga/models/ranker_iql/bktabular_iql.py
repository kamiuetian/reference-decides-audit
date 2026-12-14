from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import pandas as pd

from rga.bandit.dataset import make_bandit_dataset
from rga.data.processed import build_user_histories, load_processed, popularity_from_train
from rga.encoders.texthash import TextHashEncoder


def _expectile(values: List[float], tau: float) -> float:
    if not values:
        return 0.0
    mu = float(np.mean(values))
    for _ in range(5):
        w = [tau if v >= mu else (1.0 - tau) for v in values]
        mu = float(np.average(values, weights=w))
    return mu


def _safe_minmax(value: float, lo: float, hi: float) -> float:
    rng = hi - lo
    if rng <= 1e-9:
        return 0.0
    return float((value - lo) / rng)


def _normalize_local_dict(scores: Dict[int, float]) -> Dict[int, float]:
    if not scores:
        return {}
    vals = list(scores.values())
    lo = float(min(vals))
    hi = float(max(vals))
    if hi - lo <= 1e-9:
        return {int(i): 1.0 for i in scores}
    return {int(i): float((s - lo) / (hi - lo)) for i, s in scores.items()}


def _l2norm(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True) + 1e-9
    return x / n


@dataclass
class TabularIQL:
    gamma: float = 0.95
    tau: float = 0.7
    lr: float = 0.1
    epochs: int = 3

    q_weight: float = 0.55
    cf_weight: float = 0.25
    lambda_item_reward: float = 0.15
    lambda_pop: float = 0.05

    alpha_min: float = 0.35
    alpha_max: float = 0.85
    conflict_penalty: float = 0.10
    sparse_ref: float = 12.0

    recent_k: int = 5
    cf_recent_k: int = 10
    embed_dim: int = 256
    reward_col: str = "reward"
    cf_model_path: str | None = None

    # Retained for backwards compatibility with earlier CLI/configs.
    lambda_sem: float = 0.45

    Q: Dict[Tuple[int, int], float] = field(default_factory=dict)
    V: Dict[int, float] = field(default_factory=dict)
    pop: Dict[int, int] | None = None
    item_reward: Dict[int, float] = field(default_factory=dict)
    user_counts: Dict[int, int] = field(default_factory=dict)
    user_profiles: Dict[int, np.ndarray] = field(default_factory=dict)
    user_histories: Dict[int, List[int]] = field(default_factory=dict)
    item_embs: np.ndarray | None = None
    q_range: Tuple[float, float] = (0.0, 1.0)
    pop_range: Tuple[float, float] = (0.0, 1.0)
    item_reward_range: Tuple[float, float] = (0.0, 1.0)
    _cf_model: Any = field(default=None, init=False, repr=False, compare=False)

    def _load_or_build_item_embeddings(self, items: pd.DataFrame, index_dir: str | None = None) -> np.ndarray:
        items = items.sort_values("item_id").reset_index(drop=True)
        if index_dir is not None:
            emb_path = Path(index_dir) / "embeddings.npy"
            if emb_path.exists():
                embs = np.load(emb_path)
                if embs.shape[0] == len(items):
                    return _l2norm(embs.astype(np.float32))

        texts = []
        for _, row in items.iterrows():
            title = str(row.get("title", ""))
            feats = str(row.get("item_features", ""))
            texts.append(f"{title} {feats}".strip())
        enc = TextHashEncoder(dim=self.embed_dim, seed=42)
        embs = enc.encode_batch(texts)
        return _l2norm(embs.astype(np.float32))

    def _build_user_profiles(self, train: pd.DataFrame, item_embs: np.ndarray) -> Dict[int, np.ndarray]:
        reward_col = self.reward_col if self.reward_col in train.columns else ("label" if "label" in train.columns else None)
        train = train.sort_values(["user_id", "timestamp"])
        out: Dict[int, np.ndarray] = {}
        for u, g in train.groupby("user_id"):
            g = g.tail(self.recent_k)
            idx = g["item_id"].to_numpy(dtype=np.int64, copy=False)
            vecs = item_embs[idx]
            if reward_col is not None:
                weights = g[reward_col].to_numpy(dtype=np.float32, copy=False)
                weights = np.clip(weights, 1e-4, None)
                user_vec = np.average(vecs, axis=0, weights=weights)
            else:
                user_vec = vecs.mean(axis=0)
            out[int(u)] = _l2norm(user_vec.reshape(1, -1))[0]
        return out

    def _get_cf_model(self):
        if self._cf_model is not None:
            return self._cf_model
        if not self.cf_model_path:
            return None
        path = Path(self.cf_model_path)
        if not path.exists():
            print(f"[M4-IQL] CF model not found at {path}; continuing without CF prior.")
            return None
        with path.open("rb") as f:
            self._cf_model = pickle.load(f)
        return self._cf_model

    def fit(self, processed_dir: str, index_dir: str | None = None, cf_model_path: str | None = None) -> "TabularIQL":
        _, items, _, train, _, _ = load_processed(processed_dir)
        self.pop = popularity_from_train(train).to_dict()
        self.user_counts = train.groupby("user_id").size().astype(int).to_dict()
        self.user_histories = build_user_histories(train)
        self.cf_model_path = cf_model_path or self.cf_model_path
        self._cf_model = None

        reward_col = self.reward_col if self.reward_col in train.columns else ("label" if "label" in train.columns else None)
        if reward_col is not None:
            self.item_reward = train.groupby("item_id")[reward_col].mean().astype(float).to_dict()
        else:
            self.item_reward = {int(i): 1.0 for i in train["item_id"].unique().tolist()}

        pop_vals = list(self.pop.values()) if self.pop else [0.0]
        self.pop_range = (float(min(pop_vals)), float(max(pop_vals)))
        item_reward_vals = list(self.item_reward.values()) if self.item_reward else [0.0]
        self.item_reward_range = (float(min(item_reward_vals)), float(max(item_reward_vals)))

        self.item_embs = self._load_or_build_item_embeddings(items, index_dir=index_dir)
        self.user_profiles = self._build_user_profiles(train, self.item_embs)

        trans = make_bandit_dataset(processed_dir, recent_k=self.recent_k)
        user_actions: Dict[int, List[int]] = {}
        for tr in trans:
            user_actions.setdefault(tr.user_id, []).append(tr.item_id)

        for u, acts in user_actions.items():
            if reward_col is not None:
                rewards_u = train.loc[train["user_id"] == int(u), reward_col].astype(float).tolist()
                v0 = float(np.mean(rewards_u)) if rewards_u else 0.0
            else:
                v0 = float(np.mean([self.pop.get(a, 0) for a in acts])) if acts else 0.0
            self.V[int(u)] = float(v0)

        for _ in range(self.epochs):
            for tr in trans:
                u, a, r, un = tr.user_id, tr.item_id, tr.reward, tr.user_id_next
                v_next = self.V.get(un, 0.0)
                target = float(r) + self.gamma * v_next
                qa = self.Q.get((u, a), 0.0)
                self.Q[(u, a)] = (1.0 - self.lr) * qa + self.lr * target
            for u, acts in user_actions.items():
                vals = [self.Q.get((u, a), 0.0) for a in set(acts)]
                self.V[u] = _expectile(vals, self.tau) if vals else 0.0

        q_vals = list(self.Q.values()) if self.Q else [0.0]
        self.q_range = (float(min(q_vals)), float(max(q_vals)))
        return self

    def _semantic_score(self, user_id: int, item_id: int) -> float:
        if self.item_embs is None or item_id < 0 or item_id >= len(self.item_embs):
            return 0.0
        user_vec = self.user_profiles.get(int(user_id))
        if user_vec is None:
            return 0.0
        sem = float(np.dot(user_vec, self.item_embs[int(item_id)]))
        return 0.5 * (sem + 1.0)

    def _cf_scores(self, user_id: int, candidates: List[int], seen: Set[int]) -> Dict[int, float]:
        model = self._get_cf_model()
        if model is None:
            return {}
        cand_set = {int(i) for i in candidates if int(i) not in seen}
        if not cand_set:
            return {}
        history = self.user_histories.get(int(user_id), [])
        seeds = history[-self.cf_recent_k :] if self.cf_recent_k > 0 else history
        if not seeds:
            return {}

        raw: Dict[int, float] = {}
        for pos, item_id in enumerate(reversed(seeds), start=1):
            weight = 1.0 / float(pos)
            for nbr, sim in model._similar_items(int(item_id)):
                nbr = int(nbr)
                if nbr not in cand_set:
                    continue
                raw[nbr] = raw.get(nbr, 0.0) + weight * float(sim)
        return _normalize_local_dict(raw)

    def _engagement_components(self, user_id: int, candidates: List[int], seen: Set[int]) -> Dict[int, Dict[str, float]]:
        cf_norms = self._cf_scores(user_id, candidates, seen)
        weights = {
            "q": max(0.0, float(self.q_weight)),
            "cf": max(0.0, float(self.cf_weight if self.cf_model_path else 0.0)),
            "item_reward": max(0.0, float(self.lambda_item_reward)),
            "pop": max(0.0, float(self.lambda_pop)),
        }
        weight_sum = sum(weights.values())
        if weight_sum <= 1e-12:
            weights = {"q": 1.0, "cf": 0.0, "item_reward": 0.0, "pop": 0.0}
            weight_sum = 1.0
        weights = {k: v / weight_sum for k, v in weights.items()}

        out: Dict[int, Dict[str, float]] = {}
        for item_id in candidates:
            item_id = int(item_id)
            if item_id in seen:
                continue
            q_val = self.Q.get((int(user_id), item_id))
            q_norm = _safe_minmax(float(q_val), *self.q_range) if q_val is not None else 0.0
            pop_norm = _safe_minmax(float(self.pop.get(item_id, 0)) if self.pop else 0.0, *self.pop_range)
            item_reward_norm = _safe_minmax(float(self.item_reward.get(item_id, 0.0)), *self.item_reward_range)
            cf_norm = float(cf_norms.get(item_id, 0.0))
            eng = (
                weights["q"] * q_norm
                + weights["cf"] * cf_norm
                + weights["item_reward"] * item_reward_norm
                + weights["pop"] * pop_norm
            )
            out[item_id] = {
                "eng": float(eng),
                "q_norm": float(q_norm),
                "cf_norm": float(cf_norm),
                "item_reward_norm": float(item_reward_norm),
                "pop_norm": float(pop_norm),
            }
        return out

    def _engagement_weight(self, user_id: int) -> float:
        n_user = float(self.user_counts.get(int(user_id), 0))
        base = float(min(1.0, np.log1p(n_user) / np.log1p(max(2.0, self.sparse_ref))))
        alpha = self.alpha_min + (self.alpha_max - self.alpha_min) * base
        return float(min(max(alpha, self.alpha_min), self.alpha_max))

    def score_candidates(self, user_id: int, candidates: List[int], seen: Set[int]) -> Dict[int, Dict[str, float]]:
        alpha = self._engagement_weight(user_id)
        engagement = self._engagement_components(user_id, candidates, seen)
        scores: Dict[int, Dict[str, float]] = {}

        for item_id, parts in engagement.items():
            sem = self._semantic_score(user_id, int(item_id))
            eng = float(parts["eng"])
            conflict = abs(eng - sem)
            total = alpha * eng + (1.0 - alpha) * sem - self.conflict_penalty * conflict
            scores[int(item_id)] = {
                "score": float(total),
                "eng": float(eng),
                "sem": float(sem),
                "conflict": float(conflict),
                "w_eng": float(alpha),
                "w_sem": float(1.0 - alpha),
                **parts,
            }
        return scores

    def rank_from_candidates(self, user_id: int, candidates: List[int], seen: Set[int], k: int) -> List[int]:
        scored = self.score_candidates(user_id, candidates, seen)
        ranked = [i for i, meta in sorted(scored.items(), key=lambda x: (-x[1]["score"], x[0]))]
        return ranked[:k]

    def diagnostics_for_recs(self, user_id: int, recs: List[int], seen: Set[int]) -> Dict[str, float]:
        if not recs:
            return {"semantic_coherence": 0.0, "avg_conflict": 0.0, "high_conflict_rate": 0.0}
        scored = self.score_candidates(user_id, recs, seen)
        top_meta = [scored[i] for i in recs if i in scored]
        avg_conflict = float(np.mean([m["conflict"] for m in top_meta])) if top_meta else 0.0
        high_conflict_rate = float(np.mean([1.0 if m["conflict"] >= 0.5 else 0.0 for m in top_meta])) if top_meta else 0.0

        coherence = 0.0
        if self.item_embs is not None and len(recs) > 1:
            vecs = self.item_embs[np.array([int(i) for i in recs], dtype=np.int64)]
            sims = vecs @ vecs.T
            triu = sims[np.triu_indices_from(sims, k=1)]
            coherence = float(np.mean(triu)) if triu.size > 0 else 0.0
            coherence = 0.5 * (coherence + 1.0)

        return {
            "semantic_coherence": float(coherence),
            "avg_conflict": float(avg_conflict),
            "high_conflict_rate": float(high_conflict_rate),
        }
