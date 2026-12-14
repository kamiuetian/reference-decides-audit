"""Strict, opt-in conflict references independent of candidate retrieval scores.

An absent field deliberately retains the caller's historical ANN/profile
fallback. An explicit field never falls back: malformed references are errors.
All-zero references are valid (the frozen ANN function is sparse).
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from numbers import Integral, Real
from typing import Any


CONFLICT_REFERENCE_FIELD = "conflict_reference_scores"


def _item_ids(candidate_ids: Iterable[int]) -> list[int]:
    items = []
    for item_id in candidate_ids:
        if isinstance(item_id, bool) or not isinstance(item_id, Integral):
            raise ValueError("Conflict reference candidate IDs must be integers")
        items.append(int(item_id))
    if len(set(items)) != len(items):
        raise ValueError("Conflict reference candidate IDs must be unique")
    return items


def _finite_score(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("Conflict reference scores must be finite numeric values")
    score = float(value)
    if not math.isfinite(score):
        raise ValueError("Conflict reference scores must be finite numeric values")
    return score


def parse_conflict_reference_scores(
    row: Mapping[str, Any], candidate_ids: Iterable[int],
) -> dict[int, float] | None:
    """Read the optional aligned JSON array, rejecting malformed explicit data."""
    if CONFLICT_REFERENCE_FIELD not in row:
        return None
    items = _item_ids(candidate_ids)
    values = row[CONFLICT_REFERENCE_FIELD]
    if not isinstance(values, list) or len(values) != len(items):
        raise ValueError("conflict_reference_scores must be an aligned candidate-score array")
    return {item_id: _finite_score(value) for item_id, value in zip(items, values)}


def get_conflict_reference_scores(
    context: Mapping[str, Any] | None, candidate_ids: Iterable[int] | None = None,
) -> dict[int, float] | None:
    """Validate an optional context map; None means only that the key is absent.

    Every requested item must be covered. Extra entries are permitted because
    a context may include training-seen candidates filtered out by a ranker.
    """
    if context is None or CONFLICT_REFERENCE_FIELD not in context:
        return None
    values = context[CONFLICT_REFERENCE_FIELD]
    if not isinstance(values, Mapping):
        raise ValueError("conflict_reference_scores context must be an item-score mapping")
    scores = {}
    for item_id, value in values.items():
        if isinstance(item_id, bool) or not isinstance(item_id, Integral):
            raise ValueError("Conflict reference score-map keys must be integers")
        scores[int(item_id)] = _finite_score(value)
    if candidate_ids is not None:
        missing = set(_item_ids(candidate_ids)).difference(scores)
        if missing:
            raise ValueError(f"Conflict reference does not cover {len(missing)} candidate items")
    return scores
