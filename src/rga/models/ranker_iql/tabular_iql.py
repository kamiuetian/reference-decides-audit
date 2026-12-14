from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, Tuple, List, Set, Any

import numpy as np

from rga.bandit.dataset import make_bandit_dataset
from rga.data.processed import load_processed, popularity_from_train, seen_items_from_train
from rga.eval.conflict_reference import get_conflict_reference_scores


def _expectile(values: List[float], tau: float) -> float:
    if not values:
        return 0.0
    mu = float(np.mean(values))
    for _ in range(5):
        w = [tau if v >= mu else (1 - tau) for v in values]
        mu = float(np.average(values, weights=w))
    return mu


def _normalize_dict(scores: Dict[int, float]) -> Dict[int, float]:
    if not scores:
        return {}
    vals = np.asarray(list(scores.values()), dtype=float)
    mx = float(vals.max())
    mn = float(vals.min())
    rng = mx - mn
    if rng <= 1e-9:
        return {int(k): 0.0 for k in scores.keys()}
    return {int(k): float((v - mn) / rng) for k, v in scores.items()}


@dataclass
class TabularIQL:
    gamma: float = 0.95
    tau: float = 0.7
    lr: float = 0.1
    epochs: int = 3
    lambda_pop: float = 0.1
    reward_mode: str = "binary"
    rating_weight: float = 0.5
    click_weight: float = 0.2
    like_weight: float = 0.3
    follow_weight: float = 0.4
    dwell_weight: float = 0.2
    comment_weight: float = 0.2
    forward_weight: float = 0.2
    long_view_weight: float = 0.25
    profile_weight: float = 0.15
    hate_weight: float = 0.3
    tail_bonus: float = 0.0
    head_fraction: float = 0.1
    semantic_weight: float = 0.25
    conflict_penalty: float = 0.15
    # Dataset-adaptive candidate-aware fusion controls.
    # rank_anchor_weight preserves the M3 candidate ordering when RL reward
    # priors over-explore (important for large sparse catalogs such as KuaiRand).
    rank_anchor_weight: float = 0.0
    # Optional explicit Q/fallback fusion weight. If None, q weight is derived from semantic_weight.
    # This is useful for very sparse catalogs where fallback Q-priors can over-rerank strong CF candidates.
    q_score_weight: float | None = None
    # Explicit scoring-component ablation: replace every Q signal (including
    # fallback priors and the Q side of the disagreement term) with zero.
    # This does not alter or delete the fitted Q model used by the reference.
    disable_learned_q_contribution: bool = False
    cf_score_weight: float = 0.10
    pop_score_weight: float = 0.10
    fallback_item_weight: float = 0.65
    fallback_user_weight: float = 0.25
    fallback_pop_weight: float = 0.10
    adaptive_blend: bool = True
    sparse_user_threshold: int = 20
    seed: int = 42
    shuffle_transitions: bool = False

    # Low-rank completion of the learned tabular Bellman-Q surface. Evaluation
    # removes training items, so a (user, item) table alone has zero usable
    # coverage by construction. The factorizer is fitted only to learned Q
    # targets and supplies out-of-table predictions when both the user and item
    # were observed during offline training. The empirical prior remains a
    # separately identifiable last-resort ablation.
    q_generalizer: str = "low_rank"
    generalizer_rank: int = 16
    generalizer_epochs: int = 6
    generalizer_lr: float = 0.03
    generalizer_reg: float = 0.01
    q_generalizer_enabled: bool = True

    Q: Dict[Tuple[int, int], float] = field(default_factory=dict)
    V: Dict[int, float] = field(default_factory=dict)
    pop: Dict[int, int] | None = None
    pop_max: float = 1.0
    user_hist_len: Dict[int, int] = field(default_factory=dict)

    # RQ2 sparse-reward priors. These are used when a candidate (u,i) pair has no direct tabular Q.
    item_reward_mean: Dict[int, float] = field(default_factory=dict)
    user_reward_mean: Dict[int, float] = field(default_factory=dict)
    global_reward_mean: float = 0.0
    q_pair_count: int = 0
    generalizer_user_index: Dict[int, int] = field(default_factory=dict)
    generalizer_item_index: Dict[int, int] = field(default_factory=dict)
    generalizer_user_factors: np.ndarray | None = None
    generalizer_item_factors: np.ndarray | None = None
    generalizer_user_bias: np.ndarray | None = None
    generalizer_item_bias: np.ndarray | None = None
    generalizer_global_mean: float = 0.0
    generalizer_train_rmse: float = float("nan")

    def fit(self, processed_dir: str) -> "TabularIQL":
        users, items, inter, train, val, test = load_processed(processed_dir)
        self.pop = popularity_from_train(train).to_dict()
        self.pop_max = max(1.0, float(max(self.pop.values()))) if self.pop else 1.0
        seen = seen_items_from_train(train)
        self.user_hist_len = {int(u): len(s) for u, s in seen.items()}

        trans = make_bandit_dataset(
            processed_dir,
            recent_k=3,
            reward_mode=self.reward_mode,
            rating_weight=self.rating_weight,
            click_weight=self.click_weight,
            like_weight=self.like_weight,
            follow_weight=self.follow_weight,
            dwell_weight=self.dwell_weight,
            comment_weight=self.comment_weight,
            forward_weight=self.forward_weight,
            long_view_weight=self.long_view_weight,
            profile_weight=self.profile_weight,
            hate_weight=self.hate_weight,
            tail_bonus=self.tail_bonus,
            head_fraction=self.head_fraction,
        )

        rewards_all: List[float] = []
        rewards_by_item: Dict[int, List[float]] = {}
        rewards_by_user: Dict[int, List[float]] = {}
        user_actions: Dict[int, List[int]] = {}
        for tr in trans:
            u = int(tr.user_id)
            a = int(tr.item_id)
            r = float(tr.reward)
            rewards_all.append(r)
            rewards_by_item.setdefault(a, []).append(r)
            rewards_by_user.setdefault(u, []).append(r)
            user_actions.setdefault(u, []).append(a)

        self.global_reward_mean = float(np.mean(rewards_all)) if rewards_all else 0.0
        self.item_reward_mean = {int(i): float(np.mean(rs)) for i, rs in rewards_by_item.items()}
        self.user_reward_mean = {int(u): float(np.mean(rs)) for u, rs in rewards_by_user.items()}

        for u, acts in user_actions.items():
            vals = [self.item_reward_mean.get(int(a), self.global_reward_mean) for a in acts]
            self.V[int(u)] = float(np.mean(vals)) if vals else self.global_reward_mean

        rng = np.random.default_rng(int(self.seed))
        for _ in range(self.epochs):
            if self.shuffle_transitions and len(trans) > 1:
                transition_order = rng.permutation(len(trans))
            else:
                transition_order = range(len(trans))
            for transition_idx in transition_order:
                tr = trans[int(transition_idx)]
                u, a, r, un = int(tr.user_id), int(tr.item_id), float(tr.reward), int(tr.user_id_next)
                v_next = self.V.get(un, self.user_reward_mean.get(un, self.global_reward_mean))
                target = float(r) + self.gamma * float(v_next)
                qa = self.Q.get((u, a), 0.0)
                self.Q[(u, a)] = (1.0 - self.lr) * qa + self.lr * target
            for u, acts in user_actions.items():
                vals = [self.Q.get((int(u), int(a)), self.item_reward_mean.get(int(a), self.global_reward_mean)) for a in set(acts)]
                self.V[int(u)] = _expectile(vals, self.tau) if vals else self.user_reward_mean.get(int(u), self.global_reward_mean)

        self.q_pair_count = len(self.Q)
        self._fit_q_generalizer()
        return self

    def _fit_q_generalizer(self) -> None:
        """Fit seeded low-rank matrix completion to learned tabular Q values."""
        if str(self.q_generalizer).lower() != "low_rank" or not self.Q:
            return
        rank = max(1, int(self.generalizer_rank))
        epochs = max(0, int(self.generalizer_epochs))
        if epochs == 0:
            return

        pairs = list(self.Q.items())
        user_ids = sorted({int(key[0]) for key, _ in pairs})
        item_ids = sorted({int(key[1]) for key, _ in pairs})
        self.generalizer_user_index = {u: idx for idx, u in enumerate(user_ids)}
        self.generalizer_item_index = {i: idx for idx, i in enumerate(item_ids)}
        user_rows = np.fromiter(
            (self.generalizer_user_index[int(key[0])] for key, _ in pairs),
            dtype=np.int64,
            count=len(pairs),
        )
        item_rows = np.fromiter(
            (self.generalizer_item_index[int(key[1])] for key, _ in pairs),
            dtype=np.int64,
            count=len(pairs),
        )
        targets = np.fromiter((float(value) for _, value in pairs), dtype=np.float64, count=len(pairs))

        rng = np.random.default_rng(int(self.seed) + 7919)
        self.generalizer_global_mean = float(targets.mean())
        self.generalizer_user_factors = rng.normal(0.0, 0.03, size=(len(user_ids), rank)).astype(np.float32)
        self.generalizer_item_factors = rng.normal(0.0, 0.03, size=(len(item_ids), rank)).astype(np.float32)
        self.generalizer_user_bias = np.zeros(len(user_ids), dtype=np.float32)
        self.generalizer_item_bias = np.zeros(len(item_ids), dtype=np.float32)

        learning_rate = max(1e-6, float(self.generalizer_lr))
        regularization = max(0.0, float(self.generalizer_reg))
        batch_size = min(32768, max(1024, len(pairs)))
        order = np.arange(len(pairs), dtype=np.int64)

        for _ in range(epochs):
            if len(order) > 1:
                rng.shuffle(order)
            for start in range(0, len(order), batch_size):
                batch = order[start : start + batch_size]
                ub = user_rows[batch]
                ib = item_rows[batch]
                yb = targets[batch]
                uf = self.generalizer_user_factors[ub].astype(np.float64, copy=True)
                itf = self.generalizer_item_factors[ib].astype(np.float64, copy=True)
                bu = self.generalizer_user_bias[ub].astype(np.float64, copy=True)
                bi = self.generalizer_item_bias[ib].astype(np.float64, copy=True)
                pred = self.generalizer_global_mean + bu + bi + np.sum(uf * itf, axis=1)
                error = np.clip(pred - yb, -10.0, 10.0)

                unique_u, inverse_u = np.unique(ub, return_inverse=True)
                grad_u = np.zeros((len(unique_u), rank), dtype=np.float64)
                grad_bu = np.zeros(len(unique_u), dtype=np.float64)
                np.add.at(grad_u, inverse_u, error[:, None] * itf + regularization * uf)
                np.add.at(grad_bu, inverse_u, error + regularization * bu)
                count_u = np.maximum(1, np.bincount(inverse_u, minlength=len(unique_u))).astype(np.float64)
                self.generalizer_user_factors[unique_u] -= (
                    learning_rate * grad_u / count_u[:, None]
                ).astype(np.float32)
                self.generalizer_user_bias[unique_u] -= (
                    learning_rate * grad_bu / count_u
                ).astype(np.float32)

                unique_i, inverse_i = np.unique(ib, return_inverse=True)
                grad_i = np.zeros((len(unique_i), rank), dtype=np.float64)
                grad_bi = np.zeros(len(unique_i), dtype=np.float64)
                np.add.at(grad_i, inverse_i, error[:, None] * uf + regularization * itf)
                np.add.at(grad_bi, inverse_i, error + regularization * bi)
                count_i = np.maximum(1, np.bincount(inverse_i, minlength=len(unique_i))).astype(np.float64)
                self.generalizer_item_factors[unique_i] -= (
                    learning_rate * grad_i / count_i[:, None]
                ).astype(np.float32)
                self.generalizer_item_bias[unique_i] -= (
                    learning_rate * grad_bi / count_i
                ).astype(np.float32)

        squared_error = 0.0
        for start in range(0, len(targets), batch_size):
            stop = min(len(targets), start + batch_size)
            ub = user_rows[start:stop]
            ib = item_rows[start:stop]
            pred = (
                self.generalizer_global_mean
                + self.generalizer_user_bias[ub]
                + self.generalizer_item_bias[ib]
                + np.sum(self.generalizer_user_factors[ub] * self.generalizer_item_factors[ib], axis=1)
            )
            squared_error += float(np.square(pred.astype(np.float64) - targets[start:stop]).sum())
        self.generalizer_train_rmse = float(np.sqrt(squared_error / max(1, len(targets))))

    def q_score_source(self, user_id: int, item_id: int) -> str:
        """Return the auditable source used for a candidate's Q score."""
        if bool(getattr(self, "disable_learned_q_contribution", False)):
            return "disabled"
        if (int(user_id), int(item_id)) in self.Q:
            return "direct"
        enabled = bool(getattr(self, "q_generalizer_enabled", False))
        if (
            enabled
            and str(getattr(self, "q_generalizer", "none")).lower() == "low_rank"
            and int(user_id) in getattr(self, "generalizer_user_index", {})
            and int(item_id) in getattr(self, "generalizer_item_index", {})
            and getattr(self, "generalizer_user_factors", None) is not None
            and getattr(self, "generalizer_item_factors", None) is not None
        ):
            return "factorized"
        return "prior"

    def q_score_with_source(self, user_id: int, item_id: int) -> tuple[float, str]:
        source = self.q_score_source(int(user_id), int(item_id))
        if source == "disabled":
            return 0.0, source
        if source == "direct":
            return float(self.Q[(int(user_id), int(item_id))]), source
        if source == "factorized":
            uidx = self.generalizer_user_index[int(user_id)]
            iidx = self.generalizer_item_index[int(item_id)]
            score = (
                float(self.generalizer_global_mean)
                + float(self.generalizer_user_bias[uidx])
                + float(self.generalizer_item_bias[iidx])
                + float(np.dot(self.generalizer_user_factors[uidx], self.generalizer_item_factors[iidx]))
            )
            return score, source
        return self._fallback_q(int(user_id), int(item_id)), source

    def _blend_weights(self, user_id: int, ann_confidence: float | None = None) -> tuple[float, float]:
        sem_w = float(self.semantic_weight)
        if self.adaptive_blend:
            hist_len = int(self.user_hist_len.get(int(user_id), 0))
            if hist_len < int(self.sparse_user_threshold):
                sem_w = min(0.55, sem_w + 0.15)
            if ann_confidence is not None and ann_confidence < 0.30:
                sem_w = max(0.05, sem_w - 0.15)
        q_w = max(0.05, 1.0 - sem_w)
        norm = q_w + sem_w
        return q_w / norm, sem_w / norm

    def _fallback_q(self, user_id: int, item_id: int) -> float:
        # Sparse-reward fallback: combine item reward prior, user reward prior, and small popularity prior.
        item_prior = float(self.item_reward_mean.get(int(item_id), self.global_reward_mean))
        user_prior = float(self.user_reward_mean.get(int(user_id), self.global_reward_mean))
        pop_prior = 0.0
        if self.pop:
            # Cache the denominator: recomputing max(pop) for every candidate
            # made the prior-only ablation quadratic in catalog size.
            max_pop = float(getattr(self, "pop_max", 0.0) or 0.0)
            if max_pop <= 0.0:
                max_pop = max(1.0, float(max(self.pop.values())))
                self.pop_max = max_pop
            pop_prior = float(self.pop.get(int(item_id), 0)) / max_pop
        iw = max(0.0, float(self.fallback_item_weight))
        uw = max(0.0, float(self.fallback_user_weight))
        pw = max(0.0, float(self.fallback_pop_weight))
        z = iw + uw + pw
        if z <= 1e-9:
            iw, uw, pw, z = 0.65, 0.25, 0.10, 1.0
        iw, uw, pw = iw / z, uw / z, pw / z
        return iw * item_prior + uw * user_prior + pw * pop_prior

    def score_candidates(
        self,
        user_id: int,
        candidates: List[int],
        seen: Set[int],
        candidate_context: Dict[str, Any] | None = None,
    ) -> Dict[int, float]:
        conflict_reference = get_conflict_reference_scores(candidate_context, candidates)
        no_q = bool(getattr(self, "disable_learned_q_contribution", False))
        scores_q: Dict[int, float] = {}
        for i in candidates:
            i = int(i)
            if i in seen:
                continue
            # Bypass learned Q and empirical-Q fallback entirely, not just its
            # additive mixture weight: q_norm also feeds the disagreement term.
            score = 0.0 if no_q else self.q_score_with_source(int(user_id), i)[0]
            scores_q[i] = float(score)

        if not scores_q:
            return {}

        if not candidate_context:
            return scores_q

        # Use the M3 hybrid candidate score as the semantic/fusion signal.
        # Earlier code preferred ann_scores when present, which could ignore CF/hybrid conflict-aware candidate scoring.
        merged_scores = candidate_context.get("candidate_scores") or {}
        ann_scores = candidate_context.get("ann_scores") or {}
        cf_scores = candidate_context.get("cf_scores") or {}
        pop_scores = candidate_context.get("pop_scores") or {}
        ann_conf = candidate_context.get("ann_confidence")

        q_norm = _normalize_dict(scores_q)
        sem_raw = {int(i): float(merged_scores.get(int(i), ann_scores.get(int(i), 0.0))) for i in scores_q.keys()}
        ann_raw = {int(i): float(ann_scores.get(int(i), 0.0)) for i in scores_q.keys()}
        cf_raw = {int(i): float(cf_scores.get(int(i), 0.0)) for i in scores_q.keys()}
        pop_raw = {int(i): float(pop_scores.get(int(i), 0.0)) for i in scores_q.keys()}

        sem_norm = _normalize_dict(sem_raw)
        ann_norm = _normalize_dict(ann_raw)
        reference_norm = (
            _normalize_dict({i: conflict_reference[i] for i in scores_q})
            if conflict_reference is not None else None
        )
        cf_norm = _normalize_dict(cf_raw)
        pop_norm = _normalize_dict(pop_raw)

        # Rank-anchor signal: preserve the ordering induced by the M3 candidate
        # stage.  This is different from using raw candidate_scores because it
        # is robust to score scale and prevents the sparse-reward fallback from
        # destroying a strong CF/ALS candidate ordering on large catalogs.
        rank_anchor_raw: Dict[int, float] = {}
        if sem_raw:
            ordered = [int(i) for i, _ in sorted(sem_raw.items(), key=lambda x: (-float(x[1]), int(x[0])))]
        else:
            ordered = [int(i) for i in candidates if int(i) in scores_q]
        denom = max(1, len(ordered) - 1)
        for pos, item_id in enumerate(ordered):
            rank_anchor_raw[int(item_id)] = 1.0 - (float(pos) / float(denom))
        rank_anchor_norm = _normalize_dict(rank_anchor_raw)

        q_w, sem_w = self._blend_weights(int(user_id), ann_confidence=ann_conf)
        if self.q_score_weight is not None:
            # Dataset-adaptive rank preservation: cap the influence of sparse/fallback Q-priors.
            q_w = max(0.0, float(self.q_score_weight))
            sem_w = max(0.0, float(self.semantic_weight)) if sem_norm else 0.0
        if no_q:
            q_w = 0.0
            sem_w = max(0.0, float(self.semantic_weight)) if sem_norm else 0.0
        cf_w = max(0.0, float(self.cf_score_weight)) if cf_norm else 0.0
        pop_w = min(max(0.0, float(self.lambda_pop)), max(0.0, float(self.pop_score_weight))) if pop_norm else 0.0
        rank_w = max(0.0, float(self.rank_anchor_weight)) if rank_anchor_norm else 0.0
        # Renormalize so q/semantic/CF/rank-anchor are comparable.
        total = q_w + sem_w + cf_w + pop_w + rank_w
        if total <= 1e-9:
            total = 1.0
        q_w, sem_w, cf_w, pop_w, rank_w = q_w / total, sem_w / total, cf_w / total, pop_w / total, rank_w / total

        final_scores: Dict[int, float] = {}
        for i in scores_q.keys():
            qv = float(q_norm.get(i, 0.0))
            sv = float(sem_norm.get(i, 0.0))
            av = float(ann_norm.get(i, 0.0))
            cv = float(cf_norm.get(i, 0.0))
            pv = float(pop_norm.get(i, 0.0))
            rv = float(rank_anchor_norm.get(i, 0.0))
            # Penalize RL/semantic disagreement using ANN-specific semantic score when available.
            conflict_ref = reference_norm[i] if reference_norm is not None else (av if ann_scores else sv)
            conflict = abs(qv - conflict_ref)
            final_scores[i] = (
                q_w * qv
                + sem_w * sv
                + cf_w * cv
                + pop_w * pv
                + rank_w * rv
                - float(self.conflict_penalty) * conflict
            )
        return final_scores

    def rank_from_candidates(
        self,
        user_id: int,
        candidates: List[int],
        seen: Set[int],
        k: int,
        candidate_context: Dict[str, Any] | None = None,
    ) -> List[int]:
        scores = self.score_candidates(user_id, candidates, seen, candidate_context=candidate_context)
        ranked = [i for i, _ in sorted(scores.items(), key=lambda x: (-x[1], x[0]))]
        return ranked[:k]
