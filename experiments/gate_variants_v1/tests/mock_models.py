"""Picklable stand-ins for the fitted IQL and BC models (synthetic tests only)."""
import numpy as np


class MockScorer:
    def __init__(self, seed: int, q_score_weight: float = 0.2, conflict_penalty: float = 0.1):
        self.seed = int(seed)
        self.q_score_weight = q_score_weight
        self.conflict_penalty = conflict_penalty
        self.Q = {}

    def score_candidates(self, user_id, candidates, seen, candidate_context=None):
        out = {}
        for i in candidates:
            if int(i) in seen:
                continue
            rng = np.random.default_rng(hash((self.seed, int(user_id), int(i))) % (2 ** 32))
            # coarse values create ties, exercising the deterministic tie-break
            out[int(i)] = float(np.round(rng.random(), 2))
        return out
