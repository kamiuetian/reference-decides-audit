from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Set

import numpy as np

from rga.eval.semantic import semantic_conflict
from rga.eval.conflict_reference import get_conflict_reference_scores


def _normalize_scores(scores: Dict[int, float]) -> Dict[int, float]:
    """Min-max normalize one user's candidate scores onto [0, 1]."""
    if not scores:
        return {}
    values = np.asarray(list(scores.values()), dtype=float)
    minimum = float(np.nanmin(values))
    maximum = float(np.nanmax(values))
    if not np.isfinite(minimum) or not np.isfinite(maximum) or maximum - minimum <= 1e-12:
        return {int(item_id): 0.0 for item_id in scores}
    scale = maximum - minimum
    return {
        int(item_id): float((float(score) - minimum) / scale)
        for item_id, score in scores.items()
    }


@dataclass
class SafetyConstrainedIQLRanker:
    """Validation-selected per-user safety gate between IQL and BC.

    ``iql_mix_weight`` is the validation-selected maximum. At inference, the
    strongest prespecified mixture no more conflicting than that user's BC
    list is used. A value of zero is the deterministic behavior-policy
    fail-safe. No relevance label is needed to apply the gate.
    """

    iql_model: Any
    behavior_model: Any
    # Maximum IQL contribution admitted by the per-user gate.
    iql_mix_weight: float = 0.0
    mix_weight_grid: tuple[float, ...] = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)
    conflict_margin: float = 0.0
    ranking_k: int = 10
    selection_schema: str = "safety_constrained_iql_validation_v1"

    @property
    def Q(self):
        return getattr(self.iql_model, "Q", {})

    @property
    def q_generalizer(self):
        return getattr(self.iql_model, "q_generalizer", "none")

    @property
    def q_generalizer_enabled(self):
        return bool(getattr(self.iql_model, "q_generalizer_enabled", False))

    @q_generalizer_enabled.setter
    def q_generalizer_enabled(self, value: bool) -> None:
        setattr(self.iql_model, "q_generalizer_enabled", bool(value))

    @property
    def generalizer_rank(self):
        return int(getattr(self.iql_model, "generalizer_rank", 0) or 0)

    @property
    def generalizer_train_rmse(self):
        return float(getattr(self.iql_model, "generalizer_train_rmse", float("nan")))

    @property
    def global_reward_mean(self):
        return float(getattr(self.iql_model, "global_reward_mean", float("nan")))

    def q_score_source(self, user_id: int, item_id: int) -> str:
        source = getattr(self.iql_model, "q_score_source", None)
        if callable(source):
            return str(source(int(user_id), int(item_id)))
        return "direct" if (int(user_id), int(item_id)) in self.Q else "prior"

    def score_candidates_with_gate(
        self,
        user_id: int,
        candidates: List[int],
        seen: Set[int],
        candidate_context: Dict[str, Any] | None = None,
    ) -> tuple[Dict[int, float], float]:
        conflict_reference = get_conflict_reference_scores(candidate_context, candidates)
        iql_scores = self.iql_model.score_candidates(
            int(user_id), candidates, seen, candidate_context=candidate_context
        )
        bc_scores = self.behavior_model.score_candidates(
            int(user_id), candidates, seen, candidate_context=candidate_context
        )
        eligible = sorted(set(int(i) for i in iql_scores) | set(int(i) for i in bc_scores))
        if not eligible:
            return {}, 0.0
        iql_norm = _normalize_scores({i: float(iql_scores.get(i, 0.0)) for i in eligible})
        bc_norm = _normalize_scores({i: float(bc_scores.get(i, 0.0)) for i in eligible})
        semantic = (
            conflict_reference if conflict_reference is not None
            else ((candidate_context or {}).get("ann_scores") or {})
        )
        # Without the prespecified conflict reference, take the fail-safe path.
        if not semantic:
            return bc_norm, 0.0

        def mixed_scores(alpha: float) -> Dict[int, float]:
            return {
                int(i): float(alpha) * float(iql_norm.get(i, 0.0))
                + (1.0 - float(alpha)) * float(bc_norm.get(i, 0.0))
                for i in eligible
            }

        def list_conflict(scores: Dict[int, float]) -> float:
            ranked = [
                int(item_id)
                for item_id, _ in sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))[
                    : max(1, int(self.ranking_k))
                ]
            ]
            value, _ = semantic_conflict(ranked, scores, semantic)
            return float(value)

        baseline_conflict = list_conflict(bc_norm)
        maximum = min(1.0, max(0.0, float(self.iql_mix_weight)))
        allowed = sorted(
            {
                min(1.0, max(0.0, float(value)))
                for value in self.mix_weight_grid
                if float(value) <= maximum + 1e-12
            }
            | {0.0},
            reverse=True,
        )
        for alpha in allowed:
            scores = mixed_scores(alpha)
            conflict = list_conflict(scores)
            if np.isfinite(conflict) and conflict <= baseline_conflict + max(0.0, float(self.conflict_margin)) + 1e-12:
                return scores, float(alpha)
        return bc_norm, 0.0

    def score_candidates(
        self,
        user_id: int,
        candidates: List[int],
        seen: Set[int],
        candidate_context: Dict[str, Any] | None = None,
    ) -> Dict[int, float]:
        scores, _ = self.score_candidates_with_gate(
            user_id, candidates, seen, candidate_context=candidate_context
        )
        return scores

    def rank_from_candidates(
        self,
        user_id: int,
        candidates: List[int],
        seen: Set[int],
        k: int,
        candidate_context: Dict[str, Any] | None = None,
    ) -> List[int]:
        scores = self.score_candidates(
            int(user_id), candidates, seen, candidate_context=candidate_context
        )
        return [
            int(item_id)
            for item_id, _ in sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))[: int(k)]
        ]
